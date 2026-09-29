"""Instrument synthesis (additive, FM, subtractive, Karplus-Strong) and drum one-shots.

Everything is generated from scratch with numpy, so the resulting music is 100% original and
royalty-free. Instruments return float32 mono ``(n,)`` or stereo ``(n, 2)`` arrays at ``SR``.
"""
from __future__ import annotations

import functools

import numpy as np
from scipy import signal

from . import SR
from .dsp import bandpass, highpass, lowpass


def mtof(m: float) -> float:
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def _t(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.float32) / SR


def envelope(n: int, attack: float, decay: float, sustain: float, release: float, off: float) -> np.ndarray:
    """ADSR with exponential decay/release. ``off`` = note-off time in seconds; ``release`` = time to ~-40 dB."""
    t = _t(n)
    a = max(attack, 1e-4)
    e = np.where(t < a, t / a, sustain + (1.0 - sustain) * np.exp(-(t - a) / max(decay, 1e-4)))
    rel = np.exp(-np.maximum(0.0, t - off) / max(release / 4.6, 1e-4))
    return (e * rel).astype(np.float32)


def _poly_blep(ph: np.ndarray, dt: np.ndarray) -> np.ndarray:
    out = np.zeros_like(ph)
    m1 = ph < dt
    t1 = ph[m1] / dt[m1]
    out[m1] = t1 + t1 - t1 * t1 - 1.0
    m2 = ph > 1.0 - dt
    t2 = (ph[m2] - 1.0) / dt[m2]
    out[m2] = t2 * t2 + t2 + t2 + 1.0
    return out


def saw(freq, n: int, phase: float = 0.0) -> np.ndarray:
    dt = np.broadcast_to(np.asarray(freq, dtype=np.float64) / SR, (n,)).copy()
    ph = (phase + np.cumsum(dt) - dt[0]) % 1.0
    return (2.0 * ph - 1.0 - _poly_blep(ph, dt)).astype(np.float32)


def square(freq, n: int, phase: float = 0.0, width: float = 0.5) -> np.ndarray:
    return (saw(freq, n, phase) - saw(freq, n, (phase + width) % 1.0)) * 0.5


def sine(freq, n: int, phase: float = 0.0) -> np.ndarray:
    f = np.broadcast_to(np.asarray(freq, dtype=np.float64), (n,))
    ph = 2 * np.pi * (np.cumsum(f) / SR) + phase
    return np.sin(ph).astype(np.float32)


def _noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32)


def _additive(f0: float, n: int, partials, attack: float = 0.004, seed: int = 0) -> np.ndarray:
    """partials: iterable of (ratio, amplitude, decay_seconds)."""
    t = _t(n)
    out = np.zeros(n, np.float32)
    rng = np.random.default_rng(seed)
    for ratio, amp, dec in partials:
        f = f0 * ratio
        if f >= SR * 0.45 or amp < 1e-4:
            continue
        out += amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) * np.exp(-t / dec)
    att = np.clip(t / max(attack, 1e-4), 0, 1)
    return (out * att).astype(np.float32)


# --------------------------------------------------------------------------- pitched instruments

@functools.lru_cache(maxsize=256)
def piano(m: int, dur: float, vel: float = 0.7) -> np.ndarray:
    f0 = mtof(m)
    tau0 = float(np.clip(3.2 * (261.6 / f0) ** 0.55, 0.5, 7.0))
    length = min(dur + 0.35, tau0 * 3.5)
    n = int(length * SR)
    t = _t(n)
    B = 0.00035 * (f0 / 261.6) ** 0.5
    out = np.zeros(n, np.float32)
    rng = np.random.default_rng(m)
    bright = 0.35 + 0.65 * vel
    for k in range(1, 17):
        fk = f0 * k * np.sqrt(1 + B * k * k)
        if fk > 11000:
            break
        amp = (1.0 / k ** 1.25) * np.exp(-(k - 1) * (1.05 - bright) * 0.45)
        tk = tau0 / (1 + 0.32 * (k - 1))
        env = 0.55 * np.exp(-t / (tk * 0.22)) + 0.45 * np.exp(-t / tk)
        ph = rng.uniform(0, 2 * np.pi)
        partial = np.sin(2 * np.pi * fk * t + ph)
        if k <= 3:  # second string, slightly detuned -> natural beating
            partial = 0.5 * partial + 0.5 * np.sin(2 * np.pi * fk * 1.0009 * t + ph * 1.3)
        out += (amp * env * partial).astype(np.float32)
    # hammer
    hn = int(0.012 * SR)
    ham = bandpass(_noise(hn, m + 11), 1200, 5200) * np.exp(-_t(hn) / 0.003) * 0.25 * vel
    out[:hn] += ham
    att = np.clip(t / 0.002, 0, 1)
    damper = np.where(t < dur, 1.0, np.exp(-(t - dur) / 0.07))
    return (out * att * damper * 0.35).astype(np.float32)


@functools.lru_cache(maxsize=512)
def epiano(m: int, dur: float, vel: float = 0.7) -> np.ndarray:
    """Rhodes-like FM electric piano."""
    f0 = mtof(m)
    length = dur + 0.45
    n = int(length * SR)
    t = _t(n)
    index = (0.9 + 1.4 * vel) * np.exp(-t / 0.35) + 0.25
    mod = np.sin(2 * np.pi * f0 * t)
    body = np.sin(2 * np.pi * f0 * t + index * mod)
    tine = np.sin(2 * np.pi * f0 * 7.02 * t) * np.exp(-t / 0.018) * 0.18 * vel
    decay = float(np.clip(2.2 * (261.6 / f0) ** 0.4, 0.8, 4.0))
    amp = np.exp(-t / decay) * np.clip(t / 0.003, 0, 1)
    amp *= np.where(t < dur, 1.0, np.exp(-(t - dur) / 0.08))
    return ((body + tine) * amp * 0.32).astype(np.float32)


@functools.lru_cache(maxsize=512)
def pluck(m: int, dur: float, vel: float = 0.7) -> np.ndarray:
    """Bright synth pluck: saw-like partials where the highs die away first (filter-envelope feel)."""
    f0 = mtof(m)
    n = int(min(dur + 0.25, 1.4) * SR)
    partials = [(k, 1.0 / k, 0.42 / (1 + 0.55 * (k - 1))) for k in range(1, 14)]
    y = _additive(f0, n, partials, attack=0.002, seed=m)
    t = _t(n)
    y *= np.where(t < dur, 1.0, np.exp(-(t - dur) / 0.05))
    return (y * 0.30).astype(np.float32)


@functools.lru_cache(maxsize=256)
def marimba(m: int, dur: float, vel: float = 0.7) -> np.ndarray:
    f0 = mtof(m)
    d = float(np.clip(0.9 * (261.6 / f0) ** 0.6, 0.2, 1.6))
    n = int(min(max(dur, 0.2) + d * 2, 3.0) * SR)
    y = _additive(f0, n, [(1, 1.0, d), (3.93, 0.28, d * 0.22), (9.2, 0.07, d * 0.08)], attack=0.001, seed=m)
    return (y * 0.42).astype(np.float32)


@functools.lru_cache(maxsize=256)
def bell(m: int, dur: float, vel: float = 0.7) -> np.ndarray:
    """Glockenspiel / celesta."""
    f0 = mtof(m)
    n = int(min(max(dur, 0.3) + 1.6, 3.5) * SR)
    y = _additive(f0, n, [(1, 1.0, 1.1), (2.76, 0.32, 0.35), (5.4, 0.12, 0.12), (8.93, 0.06, 0.05)],
                  attack=0.001, seed=m)
    return (y * 0.30).astype(np.float32)


@functools.lru_cache(maxsize=256)
def guitar(m: int, dur: float, vel: float = 0.7) -> np.ndarray:
    """Karplus-Strong plucked string, pitch-corrected by resampling (exact tuning)."""
    f0 = mtof(m)
    period = int(np.floor(SR / f0 - 0.5))
    f_actual = SR / (period + 0.5)
    length = min(dur + 0.3, 3.0)
    n = int(length * SR * 1.02) + 64
    rng = np.random.default_rng(m)
    exc = rng.uniform(-1, 1, period).astype(np.float64)
    exc = signal.lfilter([0.5 + 0.4 * vel], [1, -(0.45 - 0.35 * vel)], exc)  # softer pick -> darker
    x = np.zeros(n)
    x[:period] = exc
    sustain = float(np.clip(1.6 * (220 / f0) ** 0.3, 0.6, 3.5))
    g = np.exp(-period / (sustain * SR)) * 1.0
    a = np.zeros(period + 2)
    a[0] = 1.0
    a[period] = -g * 0.5
    a[period + 1] = -g * 0.5
    y = signal.lfilter([1.0], a, x)
    # resample so the pitch is exactly f0
    ratio = f0 / f_actual
    idx = np.arange(int(length * SR)) * ratio
    idx = idx[idx < n - 1]
    y = np.interp(idx, np.arange(n), y)
    t = _t(len(y))
    y *= np.where(t < dur, 1.0, np.exp(-(t - dur) / 0.06))
    body = lowpass(y.astype(np.float32), 5200, 1)
    return (body * 0.5).astype(np.float32)


def _voices(f0: float, n: int, detunes_cents, seed: int, shape: str = "saw") -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros(n, np.float32)
    for c in detunes_cents:
        f = f0 * 2 ** (c / 1200)
        ph = rng.uniform(0, 1)
        out += saw(f, n, ph) if shape == "saw" else square(f, n, ph)
    return out / max(1, len(detunes_cents))


@functools.lru_cache(maxsize=256)
def pad(m: int, dur: float, vel: float = 0.7) -> np.ndarray:
    f0 = mtof(m)
    n = int((dur + 1.4) * SR)
    left = _voices(f0, n, (-9, 0, 7), m)
    right = _voices(f0, n, (-6, 2, 10), m + 101)
    sub = sine(f0 / 2, n) * 0.25
    env = envelope(n, 0.55, 1.5, 0.85, 1.4, dur)
    st = np.stack([(left + sub) * env, (right + sub) * env], axis=1)
    return (lowpass(st, 2400, 2) * 0.28).astype(np.float32)


@functools.lru_cache(maxsize=256)
def strings(m: int, dur: float, vel: float = 0.7, attack: float = 0.28) -> np.ndarray:
    f0 = mtof(m)
    n = int((dur + 0.9) * SR)
    t = _t(n)
    vib = 1 + 0.0028 * np.sin(2 * np.pi * 5.3 * t) * np.clip((t - 0.3) / 0.5, 0, 1)
    rng = np.random.default_rng(m)
    chans = []
    for side in range(2):
        acc = np.zeros(n, np.float32)
        for c in (-11, -4, 4, 12) if side == 0 else (-8, -2, 6, 10):
            acc += saw(f0 * 2 ** (c / 1200) * vib, n, rng.uniform(0, 1))
        chans.append(acc / 4)
    env = envelope(n, attack, 2.0, 0.9, 0.9, dur)
    st = np.stack(chans, axis=1) * env[:, None]
    st = lowpass(st, 900 + 2600 * vel, 2)
    return (highpass(st, 120, 1) * 0.30).astype(np.float32)


@functools.lru_cache(maxsize=256)
def supersaw(m: int, dur: float, vel: float = 0.8) -> np.ndarray:
    f0 = mtof(m)
    n = int((dur + 0.35) * SR)
    det = (-26, -17, -8, 0, 8, 17, 26)
    rng = np.random.default_rng(m)
    left = np.zeros(n, np.float32)
    right = np.zeros(n, np.float32)
    for i, c in enumerate(det):
        v = saw(f0 * 2 ** (c / 1200), n, rng.uniform(0, 1))
        if i == 3:
            left += v * 0.8
            right += v * 0.8
        elif i % 2:
            left += v
            right += v * 0.35
        else:
            right += v
            left += v * 0.35
    env = envelope(n, 0.006, 0.4, 0.75, 0.3, dur)
    st = np.stack([left, right], axis=1) * env[:, None] / 4.0
    return (lowpass(st, 5500, 2) * 0.30).astype(np.float32)


@functools.lru_cache(maxsize=256)
def lead(m: int, dur: float, vel: float = 0.8) -> np.ndarray:
    f0 = mtof(m)
    n = int((dur + 0.25) * SR)
    t = _t(n)
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5.6 * t) * np.clip((t - 0.18) / 0.25, 0, 1)
    y = 0.6 * saw(f0 * vib, n) + 0.4 * square(f0 * vib * 1.003, n)
    env = envelope(n, 0.008, 0.25, 0.7, 0.2, dur)
    return (lowpass(y * env, 3800, 2) * 0.25).astype(np.float32)


@functools.lru_cache(maxsize=256)
def whistle(m: int, dur: float, vel: float = 0.7) -> np.ndarray:
    f0 = mtof(m)
    n = int((dur + 0.2) * SR)
    t = _t(n)
    vib = 1 + 0.006 * np.sin(2 * np.pi * 5.2 * t) * np.clip((t - 0.12) / 0.2, 0, 1)
    tone = sine(f0 * vib, n) + 0.06 * sine(f0 * 2 * vib, n)
    breath = bandpass(_noise(n, m), f0 * 0.8, min(f0 * 3, 15000)) * 0.08
    env = envelope(n, 0.035, 0.3, 0.85, 0.12, dur)
    return ((tone + breath) * env * 0.26).astype(np.float32)


@functools.lru_cache(maxsize=256)
def bass(m: int, dur: float, vel: float = 0.8, kind: str = "sub") -> np.ndarray:
    f0 = mtof(m)
    n = int((dur + 0.12) * SR)
    t = _t(n)
    if kind == "sub":
        y = sine(f0, n) + 0.22 * sine(2 * f0, n)
        y = np.tanh(y * 1.4) / np.tanh(1.4)
        env = envelope(n, 0.004, 0.6, 0.85, 0.08, dur)
    elif kind == "pluck":
        y = _additive(f0, n, [(k, 1.0 / k, 0.5 / (1 + 0.8 * (k - 1))) for k in range(1, 9)], attack=0.003, seed=m)
        y += 0.5 * sine(f0, n)
        env = envelope(n, 0.003, 0.35, 0.55, 0.08, dur)
    elif kind == "saw":
        y = 0.5 * saw(f0, n) + 0.5 * saw(f0 * 1.006, n, 0.3) + 0.6 * sine(f0, n)
        y = lowpass(y, 520, 2)
        env = envelope(n, 0.004, 0.5, 0.8, 0.08, dur)
    else:  # upright / soft
        y = sine(f0, n) + 0.35 * sine(2 * f0, n) * np.exp(-t / 0.15) + 0.12 * sine(3 * f0, n) * np.exp(-t / 0.08)
        env = envelope(n, 0.012, 0.45, 0.35, 0.1, dur)
    return (y * env * 0.42).astype(np.float32)


# --------------------------------------------------------------------------- drums

@functools.lru_cache(maxsize=32)
def kick(kind: str = "edm") -> np.ndarray:
    p = {
        "edm": (165, 48, 0.030, 0.32, 1.0),
        "pop": (140, 50, 0.028, 0.30, 0.8),
        "lofi": (115, 47, 0.030, 0.24, 0.5),
        "boom": (95, 34, 0.060, 0.95, 0.3),
        "soft": (110, 52, 0.025, 0.22, 0.35),
    }[kind]
    f_start, f_end, pitch_tau, amp_tau, click = p
    n = int((amp_tau * 4 + 0.05) * SR)
    t = _t(n)
    freq = f_end + (f_start - f_end) * np.exp(-t / pitch_tau)
    body = sine(freq, n) * np.exp(-t / amp_tau)
    body = np.tanh(body * 1.6) / np.tanh(1.6)
    cn = int(0.006 * SR)
    clk = highpass(_noise(cn, 3), 2500) * np.exp(-_t(cn) / 0.0015) * 0.35 * click
    body[:cn] += clk
    if kind == "lofi":
        body = lowpass(body, 1800, 2)
    return (body * 0.9).astype(np.float32)


@functools.lru_cache(maxsize=32)
def snare(kind: str = "edm") -> np.ndarray:
    n = int(0.45 * SR)
    t = _t(n)
    tone = (sine(185, n) * np.exp(-t / 0.09) + 0.5 * sine(330, n) * np.exp(-t / 0.06))
    noise = bandpass(_noise(n, 5), 1200, 9500) * np.exp(-t / (0.14 if kind != "lofi" else 0.11))
    y = 0.55 * tone + 0.8 * noise
    if kind == "lofi":
        y = lowpass(y, 5000, 2) * 0.85
    return (y * 0.55).astype(np.float32)


@functools.lru_cache(maxsize=8)
def clap() -> np.ndarray:
    n = int(0.4 * SR)
    t = _t(n)
    env = np.zeros(n, np.float32)
    for k, off in enumerate((0.0, 0.009, 0.018, 0.027)):
        env += np.where(t >= off, np.exp(-(t - off) / (0.006 if k < 3 else 0.11)), 0.0).astype(np.float32)
    y = bandpass(_noise(n, 9), 850, 4200) * env
    y += highpass(_noise(n, 10), 5000) * env * 0.25
    return (y * 0.42).astype(np.float32)


@functools.lru_cache(maxsize=8)
def _metal(n: int) -> np.ndarray:
    freqs = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)
    out = np.zeros(n, np.float32)
    for f in freqs:
        out += square(f * 1.7, n)
    return highpass(out / len(freqs), 6500, 2)


@functools.lru_cache(maxsize=8)
def hat(open_: bool = False) -> np.ndarray:
    dec = 0.19 if open_ else 0.028
    n = int((dec * 5 + 0.01) * SR)
    t = _t(n)
    y = (0.55 * highpass(_noise(n, 12), 7000, 2) + 0.45 * _metal(n)) * np.exp(-t / dec)
    return (y * 0.30).astype(np.float32)


@functools.lru_cache(maxsize=4)
def crash() -> np.ndarray:
    n = int(2.6 * SR)
    t = _t(n)
    y = (0.7 * highpass(_noise(n, 21), 4200, 2) * np.exp(-t / 0.75)
         + 0.35 * _metal(n) * np.exp(-t / 0.45))
    y *= np.clip(t / 0.002, 0, 1)
    return (y * 0.28).astype(np.float32)


@functools.lru_cache(maxsize=4)
def rim() -> np.ndarray:
    n = int(0.08 * SR)
    t = _t(n)
    y = sine(1650, n) * np.exp(-t / 0.010) * 0.6 + bandpass(_noise(n, 31), 2000, 7000) * np.exp(-t / 0.008)
    return (y * 0.35).astype(np.float32)


@functools.lru_cache(maxsize=4)
def shaker() -> np.ndarray:
    n = int(0.12 * SR)
    t = _t(n)
    env = np.clip(t / 0.012, 0, 1) * np.exp(-np.maximum(0, t - 0.012) / 0.035)
    y = bandpass(_noise(n, 41), 5000, 13000) * env
    return (y * 0.22).astype(np.float32)


@functools.lru_cache(maxsize=4)
def snap() -> np.ndarray:
    n = int(0.15 * SR)
    t = _t(n)
    y = bandpass(_noise(n, 51), 1500, 5000) * np.exp(-t / 0.028) + sine(2200, n) * np.exp(-t / 0.006) * 0.3
    return (y * 0.45).astype(np.float32)


@functools.lru_cache(maxsize=4)
def taiko() -> np.ndarray:
    n = int(1.6 * SR)
    t = _t(n)
    freq = 46 + 34 * np.exp(-t / 0.05)
    y = sine(freq, n) * np.exp(-t / 0.55) + lowpass(_noise(n, 61), 500, 2) * np.exp(-t / 0.08) * 0.6
    return (np.tanh(y * 1.3) * 0.75).astype(np.float32)


@functools.lru_cache(maxsize=8)
def tom(freq: float = 110.0) -> np.ndarray:
    n = int(0.9 * SR)
    t = _t(n)
    y = sine(freq * (0.72 + 0.28 * np.exp(-t / 0.08)), n) * np.exp(-t / 0.28)
    y += bandpass(_noise(n, 71), 200, 1500) * np.exp(-t / 0.03) * 0.3
    return (y * 0.6).astype(np.float32)


# --------------------------------------------------------------------------- fx

def riser(duration: float, seed: int = 0) -> np.ndarray:
    n = int(duration * SR)
    t = _t(n)
    from .dsp import sweep_filter

    noise = np.stack([_noise(n, seed), _noise(n, seed + 1)], axis=1)
    y = sweep_filter(noise, 250, 9000, "lowpass")
    y = sweep_filter(y, 120, 2500, "highpass")
    amp = (t / max(duration, 1e-3)) ** 2.2
    tone_f = 180 * (6.0 ** (t / max(duration, 1e-3)))
    tone = sine(tone_f, n) * 0.18
    out = (y + tone[:, None]) * amp[:, None]
    return (out * 0.35).astype(np.float32)


def downlifter(duration: float, seed: int = 3) -> np.ndarray:
    return riser(duration, seed)[::-1].copy() * 0.8


def impact(seed: int = 5) -> np.ndarray:
    n = int(2.2 * SR)
    t = _t(n)
    boom = sine(30 + 32 * np.exp(-t / 0.18), n) * np.exp(-t / 0.7)
    hit = lowpass(_noise(n, seed), 3000, 2) * np.exp(-t / 0.12) * 0.55
    y = np.tanh((boom + hit) * 1.5) * 0.8
    return np.stack([y, y], axis=1).astype(np.float32)


def reverse_cymbal(duration: float) -> np.ndarray:
    c = crash()
    n = int(duration * SR)
    rev = c[:n][::-1] if len(c) >= n else np.concatenate([np.zeros(n - len(c), np.float32), c[::-1]])
    return (rev * np.linspace(0.2, 1.0, len(rev), dtype=np.float32) ** 2).astype(np.float32)


def clear_caches() -> None:
    for fn in (piano, epiano, pluck, marimba, bell, guitar, pad, strings, supersaw, lead, whistle, bass):
        fn.cache_clear()


def vinyl(n: int, seed: int = 81) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = rng.standard_normal(n).astype(np.float32) * 0.0035
    pops = rng.random(n) < (7.0 / SR)
    out[pops] += rng.uniform(-0.35, 0.35, pops.sum()).astype(np.float32)
    out = highpass(out, 900, 2)
    return lowpass(out, 9000, 1)
