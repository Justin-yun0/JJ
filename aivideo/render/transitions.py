"""Transition effects. Each takes frames A and B (RGB uint8, same size) and progress p in [0, 1]."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..utils import ease_in_cubic, ease_in_out_cubic, ease_in_out_quint, ease_in_out_sine, ease_out_cubic

_solid_cache: dict = {}


def _solid(shape, value: int) -> np.ndarray:
    key = (shape, value)
    if key not in _solid_cache:
        _solid_cache[key] = np.full(shape, value, np.uint8)
    return _solid_cache[key]


def crossfade(a, b, p, **_):
    e = ease_in_out_sine(p)
    return cv2.addWeighted(a, 1.0 - e, b, e, 0)


def _dip(a, b, p, value):
    col = _solid(a.shape, value)
    if p < 0.5:
        e = ease_in_out_sine(p * 2)
        return cv2.addWeighted(a, 1 - e, col, e, 0)
    e = ease_in_out_sine((p - 0.5) * 2)
    return cv2.addWeighted(col, 1 - e, b, e, 0)


def dip_black(a, b, p, **_):
    return _dip(a, b, p, 0)


def dip_white(a, b, p, **_):
    return _dip(a, b, p, 255)


def flash(a, b, p, **_):
    base = a if p < 0.5 else b
    w = math.exp(-((p - 0.5) / 0.16) ** 2) * 0.92
    return cv2.addWeighted(base, 1 - w, _solid(a.shape, 255), w, 0)


def _hshift_pair(a, b, shift: int, direction: int):
    h, w = a.shape[:2]
    shift = int(np.clip(shift, 0, w))
    out = np.empty_like(a)
    if direction > 0:   # content moves left, B enters from the right
        out[:, : w - shift] = a[:, shift:]
        out[:, w - shift:] = b[:, :shift]
    else:
        out[:, shift:] = a[:, : w - shift]
        out[:, :shift] = b[:, w - shift:]
    return out


def whip(a, b, p, direction: int = 1, **_):
    """Whip pan: fast push with heavy horizontal motion blur peaking mid-way."""
    w = a.shape[1]
    e = ease_in_out_cubic(p)
    out = _hshift_pair(a, b, int(round(e * w)), direction)
    k = int(w * 0.16 * math.sin(math.pi * p) ** 1.5)
    if k >= 3:
        out = cv2.blur(out, (k, 1))
    return out


def slide(a, b, p, direction: int = 1, **_):
    w = a.shape[1]
    e = ease_in_out_quint(p)
    out = _hshift_pair(a, b, int(round(e * w)), direction)
    k = int(w * 0.035 * math.sin(math.pi * p))
    if k >= 3:
        out = cv2.blur(out, (k, 1))
    return out


def _scale_about_center(img, s):
    h, w = img.shape[:2]
    M = np.float32([[s, 0, w / 2 * (1 - s)], [0, s, h / 2 * (1 - s)]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _zoom_blur(img, s, strength, samples: int = 5):
    if strength < 0.01:
        return _scale_about_center(img, s)
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    acc = np.zeros(small.shape, np.float32)
    for k in range(samples):
        acc += _scale_about_center(small, s * (1 + strength * k / samples))
    out = (acc / samples).astype(np.uint8)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


def zoom_in(a, b, p, **_):
    """Zoom-through: A punches in with radial blur, B lands from a zoomed-in state."""
    strength = 0.22 * math.sin(math.pi * p)
    if p < 0.5:
        s = 1 + 1.1 * ease_in_cubic(p * 2)
        out = _zoom_blur(a, s, strength)
    else:
        s = 1 + 0.9 * (1 - ease_out_cubic((p - 0.5) * 2))
        out = _zoom_blur(b, s, strength)
    # a 2-frame cross-mix right at the cut hides any pop
    if 0.45 < p < 0.55:
        other = _zoom_blur(b if p < 0.5 else a, 1.9 if p < 0.5 else 2.1, strength)
        mix = 0.5 - abs(p - 0.5) * 10
        out = cv2.addWeighted(out, 1 - mix, other, mix, 0)
    return out


def glitch(a, b, p, seed: int = 0, **_):
    base = (a if p < 0.5 else b).copy()
    h, w = base.shape[:2]
    inten = math.sin(math.pi * p)
    if inten < 0.02:
        return base
    rng = np.random.default_rng(seed + int(p * 1000))
    shift = int(w * 0.025 * inten) + 1
    out = base.copy()
    out[:, :, 0] = np.roll(base[:, :, 0], shift, axis=1)
    out[:, :, 2] = np.roll(base[:, :, 2], -shift, axis=1)
    for _ in range(int(3 + 9 * inten)):
        y0 = int(rng.integers(0, h - 2))
        hh = int(rng.integers(2, max(3, h // 12)))
        off = int(rng.integers(-w // 10, w // 10) * inten)
        out[y0:y0 + hh] = np.roll(out[y0:y0 + hh], off, axis=1)
    if inten > 0.5:
        lines = (rng.random(h) < 0.05 * inten)
        out[lines] = np.clip(out[lines].astype(np.int16) + 60, 0, 255).astype(np.uint8)
    return out


def light_leak(a, b, p, seed: int = 0, **_):
    h, w = a.shape[:2]
    base = crossfade(a, b, p)
    rng = np.random.default_rng(seed)
    lw, lh = 64, max(8, int(64 * h / w))
    yy, xx = np.mgrid[0:lh, 0:lw].astype(np.float32)
    leak = np.zeros((lh, lw, 3), np.float32)
    colors = [(255, 150, 60), (255, 90, 40), (255, 210, 120)]
    for k in range(3):
        cx = (rng.uniform(-0.3, 0.3) + (p * 1.6 - 0.3) * (1 if k % 2 == 0 else -0.6)) * lw + lw * 0.5
        cy = rng.uniform(0.2, 0.8) * lh
        r = rng.uniform(0.25, 0.5) * lw
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
        leak += g[..., None] * np.array(colors[k], np.float32)
    leak *= (math.sin(math.pi * p) ** 1.3) * 0.85
    leak = cv2.resize(leak, (w, h), interpolation=cv2.INTER_LINEAR)
    f = base.astype(np.float32)
    out = f + leak * (1 - f / 255.0)       # screen blend
    return np.clip(out, 0, 255).astype(np.uint8)


def _soft_blur(img, amount):
    if amount < 0.02:
        return img
    h, w = img.shape[:2]
    f = 1 + 18 * amount
    small = cv2.resize(img, (max(2, int(w / f)), max(2, int(h / f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def blur_dissolve(a, b, p, **_):
    amt = math.sin(math.pi * p) * 0.9
    e = ease_in_out_sine(p)
    return cv2.addWeighted(_soft_blur(a, amt), 1 - e, _soft_blur(b, amt), e, 0)


TRANSITIONS = {
    "crossfade": crossfade,
    "dip_black": dip_black,
    "dip_white": dip_white,
    "flash": flash,
    "whip": whip,
    "slide": slide,
    "zoom_in": zoom_in,
    "zoom_out": zoom_in,
    "glitch": glitch,
    "light_leak": light_leak,
    "blur_dissolve": blur_dissolve,
}


def apply(kind: str, a, b, p: float, direction: int = 1, seed: int = 0):
    fn = TRANSITIONS.get(kind, crossfade)
    return fn(a, b, float(np.clip(p, 0, 1)), direction=direction, seed=seed)
