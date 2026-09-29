"""Beat tracking and structure analysis for user-supplied music.

Onset strength (log-spectral flux) -> tempo by prior-weighted autocorrelation -> beat times by
dynamic programming (Ellis 2007) -> downbeat phase from low-frequency onsets -> bar energies
labelled as calm / build / chorus sections. Also fits a song to a target length (clean cut on a
downbeat with fade-out, or bar-aligned looping with a crossfade).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from .. import ffmpeg
from . import SR
from .composer import MusicResult, Section
from .dsp import fade, normalize_loudness

AN_SR = 22050
HOP = 512
NFFT = 2048


def _stft_mag(y: np.ndarray) -> np.ndarray:
    win = np.hanning(NFFT).astype(np.float32)
    n_frames = 1 + max(0, (len(y) - NFFT) // HOP)
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = y[idx] * win
    return np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)


def chroma(mag: np.ndarray, sr: int = AN_SR) -> np.ndarray:
    freqs = np.fft.rfftfreq(NFFT, 1 / sr)
    sel = (freqs > 60) & (freqs < 2500)
    pcs = (np.round(12 * np.log2(freqs[sel] / 440.0)) + 69).astype(int) % 12
    out = np.zeros((mag.shape[0], 12), np.float32)
    for pc in range(12):
        out[:, pc] = mag[:, sel][:, pcs == pc].sum(axis=1)
    return out / (out.sum(axis=1, keepdims=True) + 1e-9)


def onset_envelope(y: np.ndarray, sr: int = AN_SR, return_mag: bool = False):
    """Returns (onset strength, low-frequency onset strength) per frame."""
    if len(y) < NFFT:
        y = np.pad(y, (0, NFFT - len(y)))
    mag = _stft_mag(y)
    freqs = np.fft.rfftfreq(NFFT, 1 / sr)
    edges = np.geomspace(30, sr / 2 * 0.95, 49)
    bands = np.stack([mag[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) + 1e-9
                      for lo, hi in zip(edges[:-1], edges[1:])], axis=1)
    logb = np.log1p(100 * bands / (bands.max() + 1e-9))
    flux = np.maximum(0, np.diff(logb, axis=0, prepend=logb[:1]))
    env = flux.sum(axis=1)
    low = flux[:, :10].sum(axis=1)
    env = env - uniform_filter1d(env, 16)
    env = np.maximum(env, 0)
    env /= env.std() + 1e-9
    low = np.maximum(low - uniform_filter1d(low, 16), 0)
    low /= low.std() + 1e-9
    if return_mag:
        return env.astype(np.float32), low.astype(np.float32), mag
    return env.astype(np.float32), low.astype(np.float32)


def estimate_tempo(env: np.ndarray, fps: float, lo: float = 60, hi: float = 180, prior: float = 110) -> float:
    """Harmonic-sum autocorrelation tempo with a log-normal prior (robust to octave/swing errors)."""
    n = len(env)
    x = env - env.mean()
    spec = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    ac /= ac[0] + 1e-9
    cands = np.arange(lo, hi + 0.01, 0.25)
    lags = 60.0 * fps / cands
    grid = np.arange(n)
    score = np.zeros_like(cands)
    for k, w in ((1, 1.0), (2, 0.5), (3, 0.33), (4, 0.25)):
        score += w * np.interp(lags * k, grid, ac, right=0.0)
    score *= np.exp(-0.5 * (np.log2(cands / prior) / 1.0) ** 2)
    best = float(cands[int(np.argmax(score))])
    # octave check: keep the "felt" tempo in the 68-135 BPM range when the evidence is comparable
    def score_at(bpm):
        return score[int(np.argmin(np.abs(cands - bpm)))]
    if best > 135 and best / 2 >= lo and score_at(best / 2) > 0.6 * score.max():
        best = float(cands[int(np.argmin(np.abs(cands - best / 2)))])
    elif best < 68 and best * 2 <= hi and score_at(best * 2) > 0.6 * score.max():
        best = float(cands[int(np.argmin(np.abs(cands - best * 2)))])
    return best


def track_beats(env: np.ndarray, fps: float, bpm: float, tightness: float = 100.0) -> np.ndarray:
    period = 60 * fps / bpm
    n = len(env)
    local = uniform_filter1d(env, max(1, int(period / 8)))
    score = np.zeros(n)
    back = -np.ones(n, dtype=int)
    lo_off, hi_off = int(round(period * 0.5)), int(round(period * 2.0))
    offsets = np.arange(lo_off, hi_off + 1)
    penalty = -tightness * (np.log(offsets / period)) ** 2
    for t in range(n):
        prev = t - offsets
        ok = prev >= 0
        if ok.any():
            cand = score[prev[ok]] + penalty[ok]
            k = int(np.argmax(cand))
            if cand[k] > 0:
                score[t] = local[t] + cand[k]
                back[t] = prev[ok][k]
                continue
        score[t] = local[t]
    tail = max(1, int(period))
    end = n - tail + int(np.argmax(score[-tail:]))
    beats = [end]
    while back[beats[-1]] >= 0:
        beats.append(back[beats[-1]])
    beats = np.array(beats[::-1])
    # frame index -> time of the STFT window centre, where spectral flux peaks relative to the onset
    beats = beats + (NFFT / 2) / HOP
    # extend the grid to the start/end so the whole song is covered
    times = beats / fps
    per = 60.0 / bpm
    head = np.arange(times[0] - per, -1e-6, -per)[::-1] if len(times) else np.zeros(0)
    total = n / fps
    tail_t = np.arange(times[-1] + per, total, per) if len(times) else np.zeros(0)
    return np.concatenate([head, times, tail_t])


def downbeat_phase(beats: np.ndarray, fps: float, low: np.ndarray, chrom: np.ndarray) -> int:
    """Bar phase where bass onsets and harmonic (chord) changes line up best."""
    if len(beats) < 8:
        return 0
    frames = np.clip(np.round(beats * fps).astype(int), 0, len(low) - 1)
    # chroma averaged over each beat, then change between consecutive beats
    bounds = np.concatenate([frames, [len(chrom)]])
    per_beat = np.stack([chrom[a:max(a + 1, b)].mean(axis=0) for a, b in zip(bounds[:-1], bounds[1:])])
    change = np.concatenate([[0.0], np.abs(np.diff(per_beat, axis=0)).sum(axis=1)])
    lo_s = low[frames]
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    combined = 0.5 * z(lo_s) + z(change)
    scores = [combined[k::4].mean() if len(combined[k::4]) else -9 for k in range(4)]
    return int(np.argmax(scores))


def analyze_music(path: str, target_duration: float | None = None) -> MusicResult:
    audio = ffmpeg.read_audio(path, sr=SR, channels=2)
    if not len(audio):
        raise ValueError(f"음악 파일을 읽을 수 없습니다: {path}")
    mono = ffmpeg.read_audio(path, sr=AN_SR, channels=1)[:, 0]
    fps = AN_SR / HOP
    env, low, mag = onset_envelope(mono, return_mag=True)
    bpm = estimate_tempo(env, fps)
    beats = track_beats(env, fps, bpm)
    beats = beats[beats < len(audio) / SR]
    phase = downbeat_phase(beats, fps, low, chroma(mag))
    downbeats = beats[phase::4]
    if phase > 0 and len(beats) > phase:  # keep a bar line at the very beginning of the grid
        downbeats = np.concatenate([[max(0.0, downbeats[0] - 4 * 60 / bpm)], downbeats]) if downbeats[0] > 0.5 else downbeats
    res = MusicResult(audio=audio.astype(np.float32), sr=SR, bpm=float(bpm), beats=beats, downbeats=downbeats,
                      sections=[], duration=len(audio) / SR, genre="custom", key="", generated=False)
    if target_duration:
        res = fit_music(res, target_duration)
    res.sections = sections_from_energy(res)
    res.audio = normalize_loudness(res.audio, -14.0, -1.2)
    return res


def sections_from_energy(res: MusicResult) -> list[Section]:
    db = res.downbeats[res.downbeats < res.duration]
    if len(db) < 2:
        return [Section("chorus", 1, 0.8, 0.0, res.duration)]
    bounds = np.concatenate([db, [res.duration]])
    energies = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = res.audio[int(a * SR):int(b * SR)]
        energies.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
    e = np.array(energies)
    e = median_filter(e, size=3, mode="nearest")
    lo, hi = np.percentile(e, 25), np.percentile(e, 75)
    norm = np.clip((e - lo) / max(1e-6, hi - lo), 0, 1)
    labels = np.where(norm > 0.66, "chorus", np.where(norm < 0.3, "verse", "build"))
    sections: list[Section] = []
    for i, lab in enumerate(labels):
        energy = {"chorus": 1.0, "build": 0.72, "verse": 0.5}[lab]
        if sections and sections[-1].name == lab:
            sections[-1].bars += 1
            sections[-1].end = float(bounds[i + 1])
        else:
            sections.append(Section(str(lab), 1, energy, float(bounds[i]), float(bounds[i + 1])))
    if sections and sections[0].start > 0:
        sections[0].start = 0.0
    res.bar_energy = [float(x) for x in norm]
    return sections


def fit_music(res: MusicResult, target: float, fade_out: float = 2.5) -> MusicResult:
    """Trim (on a downbeat, with fade) or loop (bar-aligned crossfade) a song to ``target`` seconds."""
    audio = res.audio
    bar = 240.0 / res.bpm
    if res.duration >= target:
        cut = target
        after = res.downbeats[res.downbeats >= target - 0.01]
        if len(after) and after[0] - target < bar * 0.6:
            cut = float(after[0])
        n = int(cut * SR)
        out = fade(audio[:n], 0.0, min(fade_out, cut * 0.3))
        dur = n / SR
        return MusicResult(out, SR, res.bpm, res.beats[res.beats < dur], res.downbeats[res.downbeats < dur],
                           [], dur, res.genre, res.key, False)
    # loop: repeat from the second downbeat-aligned phrase
    loop_start = float(res.downbeats[min(len(res.downbeats) - 1, 4)]) if len(res.downbeats) > 5 else 0.0
    loop_end = float(res.downbeats[-1]) if len(res.downbeats) > 1 and res.downbeats[-1] > loop_start + bar else res.duration
    segment = audio[int(loop_start * SR):int(loop_end * SR)]
    out = audio[:int(loop_end * SR)].copy()
    beats = list(res.beats[res.beats < loop_end])
    downs = list(res.downbeats[res.downbeats < loop_end])
    xf = int(0.03 * SR)
    seg_beats = res.beats[(res.beats >= loop_start) & (res.beats < loop_end)] - loop_start
    seg_downs = res.downbeats[(res.downbeats >= loop_start) & (res.downbeats < loop_end)] - loop_start
    while len(out) / SR < target + fade_out and len(segment) > SR:
        offset = len(out) / SR
        ramp = np.linspace(0, 1, xf, dtype=np.float32)[:, None]
        seg = segment.copy()
        out[-xf:] = out[-xf:] * (1 - ramp) + seg[:xf] * ramp
        out = np.concatenate([out, seg[xf:]])
        beats += list(seg_beats + offset)
        downs += list(seg_downs + offset)
    n = int(target * SR)
    out = fade(out[:n], 0.0, min(fade_out, target * 0.3))
    beats = np.array(beats)
    downs = np.array(downs)
    return MusicResult(out, SR, res.bpm, beats[beats < target], downs[downs < target], [], n / SR, res.genre,
                       res.key, False)
