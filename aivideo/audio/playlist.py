"""Several AI-composed songs joined into one soundtrack with one continuous beat grid.

Long vlogs change their background music every one to two minutes, usually at a chapter break.
Each song here is composed for its block of the edit (intro, body, a real ending), the songs
are placed back to back on bar boundaries, and the next song's quiet intro plays under the
chapter card while the previous song's last chord rings out. The combined beat/downbeat/section
grid is what the director cuts to.

Songs are independent, so they are composed in parallel worker processes when there are more
than one (falls back to sequential composition when process pools are unavailable).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from . import SR
from .composer import MusicResult, Section, compose, sections_from_bars
from .dsp import fade


@dataclass
class SongSpec:
    genre: str
    bpm: float
    hook: int = 0
    intro: int = 1
    body: int = 8
    outro: int = 1
    seed: int = 0

    @property
    def bars(self) -> int:
        return self.hook + self.intro + self.body + self.outro

    @property
    def bar_len(self) -> float:
        return 240.0 / self.bpm

    def sections(self) -> list[Section]:
        return sections_from_bars(self.hook, self.intro, self.body, self.outro, self.bpm)


def _compose_one(spec: SongSpec) -> MusicResult:
    from . import synth

    res = compose(spec.genre, spec.sections(), spec.bpm, seed=spec.seed)
    synth.clear_caches()
    return res


def compose_songs(specs: list[SongSpec], workers: int = 0) -> list[MusicResult]:
    if len(specs) <= 1:
        return [_compose_one(s) for s in specs]
    cpu = os.cpu_count() or 2
    workers = workers or max(1, min(len(specs), cpu - 1, 6))
    if workers <= 1:
        return [_compose_one(s) for s in specs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool

    try:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            return list(pool.map(_compose_one, specs))
    except (BrokenProcessPool, OSError, EOFError, RuntimeError):
        return [_compose_one(s) for s in specs]


def join_songs(specs: list[SongSpec], songs: list[MusicResult], tail: float = 2.4) -> MusicResult:
    """Place songs back to back on their bar grids and merge audio, beats, downbeats and sections."""
    offsets = []
    t = 0.0
    for spec in specs:
        offsets.append(t)
        t += spec.bars * spec.bar_len
    total = t
    n = int(round((total + tail) * SR)) + 1
    audio = np.zeros((n, 2), np.float32)
    beats, downs, sections, bar_energy = [], [], [], []
    for k, (spec, song, off) in enumerate(zip(specs, songs, offsets)):
        a = song.audio
        end_t = spec.bars * spec.bar_len
        last = k == len(specs) - 1
        if not last:
            # let the final chord ring ~1.6 s into the next song's intro, then gone
            keep = int(round((end_t + 1.6) * SR))
            a = fade(a[:keep].copy(), 0.0, 1.6)
        i = int(round(off * SR))
        j = min(n, i + len(a))
        audio[i:j] += a[: j - i]
        b = np.asarray(song.beats, dtype=float) + off
        d = np.asarray(song.downbeats, dtype=float) + off
        if not last:
            b, d = b[b < off + end_t - 1e-6], d[d < off + end_t - 1e-6]
        beats.append(b)
        downs.append(d)
        for s in song.sections:
            sections.append(Section(s.name, s.bars, s.energy, s.start + off, s.end + off))
        bar_energy += list(song.bar_energy)
    # guard against inter-sample peaks where two songs overlap
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    if peak > 0.97:
        audio *= 0.97 / peak
    first = songs[0]
    return MusicResult(audio=audio, sr=SR, bpm=first.bpm, beats=np.concatenate(beats), downbeats=np.concatenate(downs),
                       sections=sections, duration=len(audio) / SR,
                       genre=" → ".join(dict.fromkeys(s.genre for s in songs)), key=first.key, generated=True,
                       bar_energy=bar_energy)


def grid_only(specs: list[SongSpec], tail: float = 1.0) -> MusicResult:
    """Beat grid without audio (music off): same structure, silent."""
    offsets, t = [], 0.0
    beats, downs, sections = [], [], []
    for spec in specs:
        bl = spec.bar_len
        b = t + np.arange(spec.bars * 4) * (bl / 4)
        d = t + np.arange(spec.bars) * bl
        beats.append(b)
        downs.append(d)
        for s in spec.sections():
            sections.append(Section(s.name, s.bars, s.energy, s.start + t, s.end + t))
        offsets.append(t)
        t += spec.bars * bl
    beats.append(np.array([t]))
    downs.append(np.array([t]))
    return MusicResult(audio=np.zeros((1, 2), np.float32), sr=SR, bpm=specs[0].bpm, beats=np.concatenate(beats),
                       downbeats=np.concatenate(downs), sections=sections, duration=t + tail, genre="none",
                       generated=True)
