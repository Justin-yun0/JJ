"""DSP building blocks: filters, reverb, dynamics, loudness (ITU-R BS.1770 / EBU R128)."""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from . import SR


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20.0))


def as_stereo(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return np.stack([x, x], axis=1)
    if x.shape[1] == 1:
        return np.repeat(x, 2, axis=1)
    return x[:, :2]


def pan(mono: np.ndarray, position: float) -> np.ndarray:
    """Constant-power pan, position in [-1, 1]."""
    ang = (np.clip(position, -1, 1) + 1) * np.pi / 4
    return np.stack([mono * np.cos(ang), mono * np.sin(ang)], axis=1).astype(np.float32)


def _sos(kind: str, fc, order: int, sr: int):
    nyq = sr / 2
    if isinstance(fc, (tuple, list)):
        wn = [min(max(f / nyq, 1e-4), 0.999) for f in fc]
    else:
        wn = min(max(fc / nyq, 1e-4), 0.999)
    return signal.butter(order, wn, btype=kind, output="sos")


def lowpass(x: np.ndarray, fc: float, order: int = 2, sr: int = SR) -> np.ndarray:
    return signal.sosfilt(_sos("lowpass", fc, order, sr), x, axis=0).astype(np.float32)


def highpass(x: np.ndarray, fc: float, order: int = 2, sr: int = SR) -> np.ndarray:
    return signal.sosfilt(_sos("highpass", fc, order, sr), x, axis=0).astype(np.float32)


def bandpass(x: np.ndarray, lo: float, hi: float, order: int = 2, sr: int = SR) -> np.ndarray:
    return signal.sosfilt(_sos("bandpass", (lo, hi), order, sr), x, axis=0).astype(np.float32)


def sweep_filter(x: np.ndarray, fc_start: float, fc_end: float, kind: str = "lowpass", q_order: int = 2,
                 sr: int = SR, block: int = 512) -> np.ndarray:
    """Time-varying Butterworth filter (exponential cutoff sweep), processed block-wise with carried state."""
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    out = np.empty_like(x)
    nblocks = max(1, int(np.ceil(n / block)))
    zi = None
    for b in range(nblocks):
        t = b / max(1, nblocks - 1)
        fc = fc_start * (fc_end / fc_start) ** t
        sos = _sos(kind, fc, q_order, sr)
        seg = x[b * block:(b + 1) * block]
        if zi is None:
            zi = np.zeros((sos.shape[0], 2) + seg.shape[1:], dtype=np.float64)
        y, zi = signal.sosfilt(sos, seg, axis=0, zi=zi)
        out[b * block:(b + 1) * block] = y
    return out


def make_reverb_ir(seconds: float = 2.2, sr: int = SR, damping: float = 0.5, predelay: float = 0.012,
                   seed: int = 7) -> np.ndarray:
    """Stereo plate-like impulse response: decorrelated noise with frequency-dependent decay."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    ir = np.zeros((n, 2), np.float32)
    for ch in range(2):
        noise = rng.standard_normal(n).astype(np.float32)
        low = lowpass(noise, 700, 2, sr) * np.exp(-t / (seconds * 0.30))
        mid = bandpass(noise, 700, 4000, 2, sr) * np.exp(-t / (seconds * 0.22))
        high = highpass(noise, 4000, 2, sr) * np.exp(-t / (seconds * 0.22 * (1.0 - 0.7 * damping)))
        ir[:, ch] = low * 0.9 + mid * 0.8 + high * 0.45
    fade_in = np.clip(t / 0.006, 0, 1)[:, None]
    ir *= fade_in
    pd = int(predelay * sr)
    ir = np.concatenate([np.zeros((pd, 2), np.float32), ir])
    ir /= np.sqrt((ir ** 2).sum(axis=0, keepdims=True)) + 1e-9
    return ir


def convolve_reverb(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    x = as_stereo(x)
    n = len(x)
    out = np.zeros((n, 2), np.float32)
    for ch in range(2):
        out[:, ch] = signal.oaconvolve(x[:, ch], ir[:, ch], mode="full")[:n]
    return out


def delay(x: np.ndarray, time_s: float, feedback: float = 0.35, taps: int = 4, pingpong: bool = True,
          sr: int = SR) -> np.ndarray:
    x = as_stereo(x)
    d = int(time_s * sr)
    out = np.zeros_like(x)
    g = 1.0
    for k in range(1, taps + 1):
        g *= feedback
        shift = d * k
        if shift >= len(x):
            break
        src = x[:-shift] * g
        if pingpong and k % 2 == 1:
            src = src[:, ::-1]
        out[shift:] += src
    return lowpass(out, 5000, 1, sr)


def soft_clip(x: np.ndarray, drive: float = 1.0) -> np.ndarray:
    return (np.tanh(x * drive) / np.tanh(drive)).astype(np.float32)


def envelope_follow(level: np.ndarray, attack: float, release: float, rate: float) -> np.ndarray:
    """Asymmetric one-pole smoothing (block-rate signal, so a Python loop is cheap)."""
    a_att = np.exp(-1.0 / max(1e-4, attack * rate))
    a_rel = np.exp(-1.0 / max(1e-4, release * rate))
    out = np.empty_like(level)
    y = level[0] if len(level) else 0.0
    for i, v in enumerate(level):
        a = a_att if v > y else a_rel
        y = a * y + (1 - a) * v
        out[i] = y
    return out


def compress(x: np.ndarray, threshold_db: float = -18.0, ratio: float = 3.0, attack: float = 0.01,
             release: float = 0.15, makeup_db: float = 0.0, sr: int = SR, block: int = 240) -> np.ndarray:
    x = as_stereo(x)
    n = len(x)
    nb = int(np.ceil(n / block))
    pad = np.zeros((nb * block - n, 2), np.float32)
    xb = np.concatenate([x, pad]).reshape(nb, block, 2)
    rms = np.sqrt((xb ** 2).mean(axis=(1, 2)) + 1e-12)
    lvl_db = 20 * np.log10(rms)
    lvl_db = envelope_follow(lvl_db, attack, release, sr / block)
    over = np.maximum(0.0, lvl_db - threshold_db)
    gain_db = -over * (1 - 1 / ratio) + makeup_db
    gain = 10 ** (gain_db / 20)
    g = np.interp(np.arange(n), np.arange(nb) * block + block / 2, gain).astype(np.float32)
    return x * g[:, None]


def limiter(x: np.ndarray, ceiling_db: float = -1.0, lookahead: float = 0.004, release: float = 0.08,
            sr: int = SR) -> np.ndarray:
    """Look-ahead brickwall-style peak limiter (no overshoot above the ceiling on sample peaks)."""
    x = as_stereo(x)
    ceiling = db_to_gain(ceiling_db)
    peak = np.maximum(np.abs(x[:, 0]), np.abs(x[:, 1]))
    req = np.minimum(np.float32(1.0), np.float32(ceiling) / np.maximum(peak, np.float32(1e-9)))
    del peak
    la = max(1, int(lookahead * sr))
    g = minimum_filter1d(req, size=2 * la + 1, mode="nearest")
    g = uniform_filter1d(g, size=la, mode="nearest")
    if len(g):
        # release smoothing: only slows down gain *recovery*; attack stays instant thanks to the look-ahead min
        pole = np.exp(-1 / (release * sr))
        smooth, _ = signal.lfilter([1 - pole], [1, -pole], g, zi=[g[0] * pole])
        g = np.minimum(g, smooth)
    y = x * g.astype(np.float32)[:, None]
    np.clip(y, -ceiling, ceiling, out=y)
    return y.astype(np.float32, copy=False)


# --------------------------------------------------------------------------- loudness

_K1 = ([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585])
_K2 = ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621])


def integrated_lufs(x: np.ndarray, sr: int = SR, chunk_seconds: float = 10.0) -> float:
    """Integrated loudness per ITU-R BS.1770-4 (48 kHz coefficients; other rates are resampled).

    The K-weighting filters run in chunks with carried filter state, and only 100 ms energy sums are
    kept, so a 10-minute mix needs a few MB instead of several GB of float64 temporaries.
    """
    x = as_stereo(x)
    if sr != 48000:
        x = signal.resample_poly(x, 48000, sr, axis=0).astype(np.float32)
        sr = 48000
    hop = int(0.1 * sr)
    n = len(x)
    if n < int(0.4 * sr):
        y = signal.lfilter(*_K2, signal.lfilter(*_K1, x.astype(np.float64), axis=0), axis=0)
        ms = (y ** 2).mean(axis=0).sum()
        return float(-0.691 + 10 * np.log10(ms + 1e-12))
    chunk = max(hop, int(chunk_seconds * sr) // hop * hop)
    zi1 = np.zeros((2, 2))
    zi2 = np.zeros((2, 2))
    hop_energy = []
    for i in range(0, n, chunk):
        seg = x[i:i + chunk].astype(np.float64)
        y, zi1 = signal.lfilter(*_K1, seg, axis=0, zi=zi1)
        y, zi2 = signal.lfilter(*_K2, y, axis=0, zi=zi2)
        m = len(y) // hop
        if m:
            hop_energy.append((y[: m * hop] ** 2).reshape(m, hop, 2).sum(axis=1))
    e = np.concatenate(hop_energy) if hop_energy else np.zeros((0, 2))
    if len(e) < 4:
        return -70.0
    # 400 ms blocks with 75 % overlap = sums of 4 consecutive 100 ms hops
    c = np.concatenate([np.zeros((1, 2)), np.cumsum(e, axis=0)])
    z = (c[4:] - c[:-4]) / (4 * hop)
    zsum = z.sum(axis=1)
    loud = -0.691 + 10 * np.log10(zsum + 1e-12)
    gated = zsum[loud > -70]
    if not len(gated):
        return -70.0
    rel = -0.691 + 10 * np.log10(gated.mean()) - 10
    gated2 = zsum[(loud > -70) & (loud > rel)]
    return float(-0.691 + 10 * np.log10(gated2.mean() + 1e-12))


def normalize_loudness(x: np.ndarray, target_lufs: float = -14.0, ceiling_db: float = -1.0, sr: int = SR,
                       iterations: int = 2) -> np.ndarray:
    y = as_stereo(x)
    for _ in range(iterations):
        cur = integrated_lufs(y, sr)
        if cur <= -69:
            return y
        y = limiter(y * np.float32(db_to_gain(target_lufs - cur)), ceiling_db, sr=sr)
    return y


def fade(x: np.ndarray, fade_in: float = 0.0, fade_out: float = 0.0, sr: int = SR, curve: str = "sine") -> np.ndarray:
    y = x.copy()
    n = len(y)
    if fade_in > 0:
        k = min(n, int(fade_in * sr))
        ramp = np.linspace(0, 1, k, dtype=np.float32)
        ramp = np.sin(ramp * np.pi / 2) if curve == "sine" else ramp
        y[:k] *= ramp[:, None] if y.ndim == 2 else ramp
    if fade_out > 0:
        k = min(n, int(fade_out * sr))
        ramp = np.linspace(1, 0, k, dtype=np.float32)
        ramp = np.sin(ramp * np.pi / 2) if curve == "sine" else ramp
        y[n - k:] *= ramp[:, None] if y.ndim == 2 else ramp
    return y
