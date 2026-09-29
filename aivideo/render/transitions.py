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


# --------------------------------------------------------------------------- vlog-style extras

_mask_cache: dict = {}


def _coords(h: int, w: int):
    key = ("coords", h, w)
    if key not in _mask_cache:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        _mask_cache[key] = (xx / max(1, w - 1), yy / max(1, h - 1))
    return _mask_cache[key]


def _blend_mask(a, b, mask):
    """Per-pixel mix: mask=1 shows B. mask is float32 HxW."""
    mask = np.ascontiguousarray(mask, dtype=np.float32)
    return cv2.blendLinear(a, b, 1.0 - mask, mask)


def film_burn(a, b, p, seed: int = 0, **_):
    """Film burn: an orange-white flare eats the frame from one edge, the cut hides at the peak."""
    h, w = a.shape[:2]
    lw = 96
    lh = max(8, int(lw * h / w))
    rng = np.random.default_rng(seed)
    key = ("burn", lh, lw, seed)
    if key not in _mask_cache:
        noise = cv2.GaussianBlur(rng.random((lh, lw)).astype(np.float32), (0, 0), 4)
        noise = (noise - noise.min()) / max(1e-6, noise.max() - noise.min())
        xx = np.linspace(0, 1, lw, dtype=np.float32)[None, :]
        yy = np.linspace(0, 1, lh, dtype=np.float32)[:, None]
        side = int(rng.integers(4))
        grad = [xx, 1 - xx, yy * np.ones_like(xx), (1 - yy) * np.ones_like(xx)][side] * np.ones((lh, lw), np.float32)
        _mask_cache[key] = 0.62 * grad + 0.38 * noise
    field = _mask_cache[key]
    k = math.sin(math.pi * p) ** 0.8
    flick = 1.0 + 0.08 * math.sin(p * 57.0 + seed)
    m = np.clip((k * 1.45 * flick - (1 - field)) / 0.38, 0, 1)
    burn = np.zeros((lh, lw, 3), np.float32)
    burn[..., 0] = 255 * np.clip(m * 1.6, 0, 1)
    burn[..., 1] = 255 * np.clip(m * 1.1 - 0.12, 0, 1) ** 1.2
    burn[..., 2] = 255 * np.clip(m - 0.45, 0, 1) ** 1.5 * 1.8
    burn = cv2.resize(np.clip(burn, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    if 0.42 < p < 0.58:
        base = crossfade(a, b, (p - 0.42) / 0.16)
    else:
        base = a if p < 0.5 else b
    base = cv2.convertScaleAbs(base, alpha=1 + 0.5 * k)
    # screen blend: 1 - (1-a)(1-b)
    return cv2.subtract(255, cv2.multiply(cv2.subtract(255, base), cv2.subtract(255, burn), scale=1 / 255.0))


def _rotate_scale(img, angle, scale):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def spin(a, b, p, direction: int = 1, **_):
    """Spin: A whirls away, B whirls in, with rotational blur at the turn."""
    h, w = a.shape[:2]
    small = (w // 2, h // 2)
    if p < 0.5:
        e = ease_in_cubic(p * 2)
        src, ang, sc = a, direction * 70 * e, 1 + 0.35 * e
    else:
        e = 1 - ease_out_cubic((p - 0.5) * 2)
        src, ang, sc = b, -direction * 70 * e, 1 + 0.35 * e
    blur = e
    if blur < 0.05:
        return _rotate_scale(src, ang, sc)
    s = cv2.resize(src, small, interpolation=cv2.INTER_AREA)
    acc = np.zeros(s.shape, np.float32)
    n = 5
    for k in range(n):
        acc += _rotate_scale(s, ang - direction * 14 * blur * k / n, sc)
    out = (acc / n).astype(np.uint8)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


def wipe(a, b, p, direction: int = 1, **_):
    """Soft diagonal wipe."""
    h, w = a.shape[:2]
    xx, yy = _coords(h, w)
    diag = xx * 0.8 + yy * 0.2 if direction > 0 else (1 - xx) * 0.8 + yy * 0.2
    soft = 0.12
    pos = ease_in_out_cubic(p) * (1 + soft) - soft
    small = cv2.resize(diag, (w // 4, h // 4), interpolation=cv2.INTER_AREA) if w >= 64 else diag
    mask = np.clip((pos + soft - small) / soft, 0, 1)
    return _blend_mask(a, b, cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR))


def iris(a, b, p, **_):
    """Iris: B opens as a growing circle from the centre."""
    h, w = a.shape[:2]
    key = ("dist", h, w)
    if key not in _mask_cache:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
        _mask_cache[key] = d / d.max()
    d = _mask_cache[key]
    r = ease_in_out_cubic(p) * 1.08
    soft = 0.05
    small = cv2.resize(d, (w // 4, h // 4), interpolation=cv2.INTER_AREA) if w >= 64 else d
    mask = np.clip((r - small) / soft, 0, 1)
    return _blend_mask(a, b, cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR))


def luma_fade(a, b, p, **_):
    """Luminance-keyed dissolve: B's highlights bloom in first, shadows last."""
    h, w = a.shape[:2]
    lb = cv2.resize(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    lb = cv2.GaussianBlur(lb, (0, 0), 3).astype(np.float32) / 255.0
    t = ease_in_out_sine(p)
    mask = np.clip((lb - (1 - t * 1.5)) / 0.5, 0, 1)
    mask = np.maximum(mask, t ** 3)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    return _blend_mask(a, b, mask)


def push_up(a, b, p, direction: int = 1, **_):
    """Vertical push (A leaves upwards, B enters from below) - natural for 9:16 videos."""
    h, w = a.shape[:2]
    e = ease_in_out_quint(p)
    shift = int(round(e * h))
    out = np.empty_like(a)
    if direction > 0:
        out[: h - shift] = a[shift:]
        out[h - shift:] = b[:shift]
    else:
        out[shift:] = a[: h - shift]
        out[:shift] = b[h - shift:]
    k = int(h * 0.05 * math.sin(math.pi * p))
    if k >= 3:
        out = cv2.blur(out, (1, k))
    return out


def rgb_split(a, b, p, **_):
    """Chromatic punch: the image zooms and its colour channels tear apart at the cut."""
    base = a if p < 0.5 else b
    inten = math.sin(math.pi * p)
    if inten < 0.03:
        return base.copy()
    h, w = base.shape[:2]
    s = 1 + 0.12 * inten
    out = _scale_about_center(base, s)
    shift = int(w * 0.018 * inten) + 1
    res = out.copy()
    res[:, :, 0] = np.roll(out[:, :, 0], shift, axis=1)
    res[:, :, 2] = np.roll(out[:, :, 2], -shift, axis=1)
    res[:, :, 1] = np.roll(out[:, :, 1], shift // 2, axis=0)
    return res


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
    "film_burn": film_burn,
    "spin": spin,
    "wipe": wipe,
    "iris": iris,
    "luma_fade": luma_fade,
    "push_up": push_up,
    "rgb_split": rgb_split,
}


def apply(kind: str, a, b, p: float, direction: int = 1, seed: int = 0):
    fn = TRANSITIONS.get(kind, crossfade)
    return fn(a, b, float(np.clip(p, 0, 1)), direction=direction, seed=seed)
