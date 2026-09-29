"""Editing sound effects: whooshes for moving transitions, impacts for title reveals, soft pops."""
from __future__ import annotations

import functools

import numpy as np
from scipy import signal

from . import SR, synth
from .dsp import _sos, highpass, lowpass


def _moving_bandpass(x: np.ndarray, centers: np.ndarray, width: float = 1.8, block: int = 256) -> np.ndarray:
    out = np.empty_like(x)
    zi = None
    nb = int(np.ceil(len(x) / block))
    for b in range(nb):
        c = float(centers[min(len(centers) - 1, b * block)])
        sos = _sos("bandpass", (max(40.0, c / width), min(SR * 0.45, c * width)), 2, SR)
        seg = x[b * block:(b + 1) * block]
        if zi is None:
            zi = np.zeros((sos.shape[0], 2) + seg.shape[1:])
        y, zi = signal.sosfilt(sos, seg, axis=0, zi=zi)
        out[b * block:(b + 1) * block] = y
    return out


@functools.lru_cache(maxsize=16)
def whoosh(duration: float = 0.45, direction: int = 1, seed: int = 0, bright: float = 1.0) -> np.ndarray:
    n = int(duration * SR)
    t = np.linspace(0, 1, n, dtype=np.float32)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, 2)).astype(np.float32)
    peak = 0.62
    shape = np.where(t < peak, (t / peak) ** 2.2, np.exp(-((t - peak) / (1 - peak)) * 3.2))
    centers = 350 + 3200 * bright * shape
    y = _moving_bandpass(noise, centers)
    y *= shape[:, None]
    # pan sweep across the stereo field
    p = (t - 0.5) * 1.4 * direction
    ang = (np.clip(p, -1, 1) + 1) * np.pi / 4
    y[:, 0] *= np.cos(ang)
    y[:, 1] *= np.sin(ang)
    y /= np.abs(y).max() + 1e-9
    return (y * 0.55).astype(np.float32)


@functools.lru_cache(maxsize=4)
def hit(kind: str = "impact") -> np.ndarray:
    if kind == "impact":
        base = synth.impact()
        swish = whoosh(0.35, 1, 3, 1.3)
        out = np.zeros((max(len(base), len(swish)), 2), np.float32)
        out[: len(base)] += base
        out[: len(swish)] += swish * 0.35
        return out * 0.8
    if kind == "soft":
        n = int(1.4 * SR)
        tt = np.arange(n) / SR
        boom = np.sin(2 * np.pi * (48 + 20 * np.exp(-tt / 0.1)) * tt) * np.exp(-tt / 0.45)
        shimmer = highpass(np.random.default_rng(4).standard_normal(n).astype(np.float32), 6000) * np.exp(-tt / 0.5) * 0.08
        y = (boom * 0.6 + shimmer).astype(np.float32)
        return np.stack([y, y], axis=1)
    raise ValueError(kind)


@functools.lru_cache(maxsize=2)
def pop() -> np.ndarray:
    n = int(0.09 * SR)
    tt = np.arange(n) / SR
    y = np.sin(2 * np.pi * (900 - 500 * tt / tt[-1]) * tt) * np.exp(-tt / 0.018)
    y = lowpass(y.astype(np.float32), 4000, 1) * 0.35
    return np.stack([y, y], axis=1)


@functools.lru_cache(maxsize=2)
def glitch(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(0.25 * SR)
    y = np.zeros(n, np.float32)
    pos = 0
    while pos < n:
        seg = int(rng.uniform(0.008, 0.03) * SR)
        f = rng.uniform(300, 2500)
        tt = np.arange(min(seg, n - pos)) / SR
        y[pos:pos + len(tt)] = np.sign(np.sin(2 * np.pi * f * tt)) * rng.uniform(0.1, 0.35)
        pos += seg + int(rng.uniform(0, 0.01) * SR)
    y = lowpass(y, 6000, 2)
    return np.stack([y, np.roll(y, 40)], axis=1)
