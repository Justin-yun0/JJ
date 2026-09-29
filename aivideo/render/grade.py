"""Colour pipeline: per-clip normalisation (exposure / white balance) + style look.

Per-clip corrections and the style's tone curves are baked into one 3x256 LUT per clip (applied
with ``cv2.LUT``), so matching footage from different phones costs ~1 ms per frame. Saturation,
vignette, grain and letterbox bars are applied once to the composited frame.
"""
from __future__ import annotations

import cv2
import numpy as np


def _s_curve(x: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return x
    k = 6.0
    s = 1 / (1 + np.exp(-k * (x - 0.5)))
    lo, hi = 1 / (1 + np.exp(k * 0.5)), 1 / (1 + np.exp(-k * 0.5))
    s = (s - lo) / (hi - lo)
    return x + (s - x) * min(1.0, amount * 2.2)


def clip_lut(stats: dict, grade: dict) -> np.ndarray:
    x = np.arange(256, dtype=np.float64) / 255.0
    luma = float(stats.get("luma", 0.45) or 0.45)
    mean = np.array(stats.get("mean_rgb", [0.45, 0.45, 0.45]), dtype=np.float64)
    # exposure: move the median luminance towards ~0.46 with a gamma (keeps highlights)
    gamma = 1.0
    if 0.03 < luma < 0.97:
        gamma = np.clip(np.log(0.46) / np.log(luma), 0.72, 1.38) ** grade.get("exposure_normalize", 0.6)
    # white balance: partial gray-world
    gray = mean.mean()
    gains = np.clip((gray / np.maximum(mean, 1e-3)) ** grade.get("wb_normalize", 0.35), 0.9, 1.1)
    gains /= gains.mean()
    w = grade.get("warmth", 0.0)
    tint = grade.get("tint", 0.0)
    gains = gains * np.array([1 + 0.9 * w, 1 - 0.9 * tint, 1 - 0.9 * w])
    to = grade.get("teal_orange", 0.0)
    fade = grade.get("fade", 0.0)
    contrast = grade.get("contrast", 0.0)
    lut = np.zeros((256, 3), np.float64)
    for c in range(3):
        y = np.clip(x * gains[c], 0, 1) ** gamma
        y = _s_curve(y, contrast)
        if to:
            sh = np.clip(1 - 2 * y, 0, 1)
            hi = np.clip(2 * y - 1, 0, 1)
            if c == 0:
                y = y - to * 0.05 * sh + to * 0.045 * hi
            elif c == 1:
                y = y + to * 0.015 * sh + to * 0.01 * hi
            else:
                y = y + to * 0.06 * sh - to * 0.06 * hi
        if fade:
            y = fade + y * (1 - fade - fade * 0.35)
        lut[:, c] = np.clip(y, 0, 1)
    return np.clip(lut * 255 + 0.5, 0, 255).astype(np.uint8).reshape(256, 1, 3)


def apply_lut(frame: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return cv2.LUT(frame, lut)


class Look:
    """Frame-level finishing: saturation, vignette, grain, letterbox."""

    def __init__(self, grade: dict, width: int, height: int, seed: int = 0):
        self.w, self.h = width, height
        self.sat = float(grade.get("saturation", 1.0))
        self.vignette = float(grade.get("vignette", 0.0))
        self.grain = float(grade.get("grain", 0.0))
        self.letterbox = float(grade.get("letterbox", 0.0))
        self._vig = None
        if self.vignette > 0:
            yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
            nx = (xx - width / 2) / (width / 2)
            ny = (yy - height / 2) / (height / 2)
            r = np.sqrt(nx ** 2 * 0.8 + ny ** 2 * 1.0)
            m = 1.0 - self.vignette * np.clip((r - 0.45) / 0.95, 0, 1) ** 1.6
            self._vig = np.repeat((m * 255).astype(np.uint8)[..., None], 3, axis=2)
        self._grains = []
        if self.grain > 0:
            rng = np.random.default_rng(seed)
            gh, gw = max(2, height // 2), max(2, width // 2)
            for _ in range(6):
                g = rng.normal(0, 1, (gh, gw)).astype(np.float32)
                g = cv2.GaussianBlur(g, (0, 0), 0.6)
                g = cv2.resize(g, (width, height), interpolation=cv2.INTER_LINEAR)
                g = np.clip(128 + g * 22, 0, 255).astype(np.uint8)
                self._grains.append(np.repeat(g[..., None], 3, axis=2))
        self.bar = 0
        if self.letterbox and width / height >= 1.3 and width / height < self.letterbox:
            self.bar = int(round((height - width / self.letterbox) / 2))

    def apply(self, frame: np.ndarray, index: int) -> np.ndarray:
        if abs(self.sat - 1.0) > 1e-3:
            gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            frame = cv2.addWeighted(frame, self.sat, gray, 1.0 - self.sat, 0)
        if self._vig is not None:
            frame = cv2.multiply(frame, self._vig, scale=1 / 255.0)
        if self._grains:
            g = self._grains[index % len(self._grains)]
            amt = 0.18 * self.grain
            frame = cv2.addWeighted(frame, 1.0, g, amt, -128 * amt)
        return frame

    def bars(self, frame: np.ndarray) -> np.ndarray:
        if self.bar > 0:
            frame[: self.bar] = 0
            frame[-self.bar:] = 0
        return frame
