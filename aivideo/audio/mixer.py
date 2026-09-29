"""Final soundtrack: music + camera audio + sound effects, speech ducking, -14 LUFS delivery."""
from __future__ import annotations

import numpy as np

from .. import ffmpeg
from ..timeline import Timeline
from ..utils import log
from . import SR, sfx
from .dsp import as_stereo, db_to_gain, envelope_follow, fade, highpass, normalize_loudness


def _place(buf: np.ndarray, audio: np.ndarray, t: float, gain: float = 1.0) -> None:
    i = int(round(t * SR))
    if i >= len(buf) or gain == 0:
        return
    audio = as_stereo(audio)
    if i < 0:
        audio = audio[-i:]
        i = 0
    j = min(len(buf), i + len(audio))
    buf[i:j] += audio[: j - i] * gain


def _duck_envelope(n: int, spans: list, depth_db: float, attack: float = 0.08, release: float = 0.45) -> np.ndarray:
    block = 480
    nb = int(np.ceil(n / block))
    target = np.ones(nb, np.float64)
    low = db_to_gain(depth_db)
    for a, b in spans:
        i0 = max(0, int((a - 0.12) * SR / block))
        i1 = min(nb, int((b + 0.2) * SR / block) + 1)
        target[i0:i1] = low
    # release when gain goes *down* is the attack of the ducker (fast), recovery is slow
    sm = envelope_follow(target[::-1].copy(), release, attack, SR / block)[::-1]  # anticipate speech onsets
    sm = np.minimum(sm, envelope_follow(target, release, attack, SR / block))
    env = np.interp(np.arange(n), np.arange(nb) * block + block / 2, sm).astype(np.float32)
    return env


def build_soundtrack(tl: Timeline, music, out_wav: str, *, music_volume: float = 1.0, duck_db: float = -13.0,
                     original_audio: float | None = None, sfx_on: bool = True) -> str:
    n = int(round(tl.duration * SR)) + 1
    music_bus = np.zeros((n, 2), np.float32)
    voice_bus = np.zeros((n, 2), np.float32)
    fx_bus = np.zeros((n, 2), np.float32)

    if music is not None and music_volume > 0:
        m = as_stereo(music.audio)
        _place(music_bus, m[:n], 0.0, music_volume)

    # camera audio
    for clip in tl.clips:
        if clip.kind != "video" or clip.audio_gain <= 0:
            continue
        gain = clip.audio_gain if original_audio is None or clip.speech else original_audio * clip.audio_gain
        if gain <= 0:
            continue
        dur = clip.end - clip.start
        if abs(clip.speed - 1.0) > 1e-3:
            continue  # slow-motion shots stay silent (music carries them)
        audio = ffmpeg.read_audio(clip.path, clip.src_start, dur, sr=SR, channels=2)
        if not len(audio):
            continue
        if clip.speech:
            audio = highpass(audio, 80, 2)
        fi = max(0.02, min(0.25, clip.effects.get("audio_fade_in", 0.03)))
        fo = max(0.02, min(0.35, clip.effects.get("audio_fade_out", 0.05)))
        audio = fade(audio, fi, fo)
        _place(voice_bus, audio, clip.start, gain)

    # speech ducking of the music
    if tl.speech_spans:
        env = _duck_envelope(n, tl.speech_spans, duck_db)
        music_bus *= env[:, None]

    # sound effects
    if sfx_on:
        for ev in tl.sfx:
            try:
                if ev.kind == "whoosh":
                    s = sfx.whoosh(round(ev.duration, 2), ev.direction, int(ev.time * 10) % 5)
                    _place(fx_bus, s, ev.time - ev.duration * 0.62, ev.gain)
                elif ev.kind in ("impact", "soft"):
                    _place(fx_bus, sfx.hit(ev.kind), ev.time, ev.gain)
                elif ev.kind == "pop":
                    _place(fx_bus, sfx.pop(), ev.time, ev.gain)
                elif ev.kind == "glitch":
                    _place(fx_bus, sfx.glitch(), ev.time - 0.08, ev.gain)
            except Exception as exc:  # never let an effect break the render
                log.debug("sfx %s failed: %s", ev.kind, exc)

    mix = music_bus * 0.9 + voice_bus + fx_bus * 0.8
    mix = normalize_loudness(mix, -14.0, -1.0)
    mix = fade(mix, 0.01, max(0.3, min(1.5, tl.fade_out + 0.4)))
    ffmpeg.write_wav(out_wav, mix, SR)
    return out_wav
