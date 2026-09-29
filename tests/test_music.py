import numpy as np
import pytest

from aivideo.audio import dsp, synth
from aivideo.audio.beats import analyze_music
from aivideo.audio.composer import GENRES, compose, plan_sections, sections_from_bars, _layout_body
from aivideo import ffmpeg


def test_loudness_meter_matches_bs1770():
    t = np.arange(48000 * 3) / 48000
    x = (np.sin(2 * np.pi * 997 * t) * 10 ** (-20 / 20)).astype(np.float32)
    # a -20 dBFS sine in both channels reads -20 LUFS
    assert abs(dsp.integrated_lufs(np.stack([x, x], 1)) + 20.0) < 0.2


def test_limiter_never_exceeds_ceiling():
    n = np.random.default_rng(0).standard_normal((48000, 2)).astype(np.float32)
    y = dsp.limiter(n, -1.0)
    assert np.abs(y).max() <= 10 ** (-1 / 20) + 1e-6


@pytest.mark.parametrize("b", list(range(1, 130)))
def test_section_layout_always_sums(b):
    secs = _layout_body(b)
    assert sum(s.bars for s in secs) == b
    assert all(s.bars >= 1 for s in secs)


@pytest.mark.parametrize("genre", list(GENRES))
def test_every_genre_composes_clean_audio(genre):
    bpm = float(np.mean(GENRES[genre]["bpm"]))
    secs = sections_from_bars(0, 1, 6, 1, bpm)
    m = compose(genre, secs, bpm, seed=1)
    synth.clear_caches()
    a = m.audio
    assert a.ndim == 2 and a.shape[1] == 2
    assert np.isfinite(a).all()
    assert np.abs(a).max() <= 10 ** (-1.2 / 20) + 1e-4
    assert abs(dsp.integrated_lufs(a) + 14.0) < 1.0
    bar = 240 / bpm
    assert abs(m.downbeats[1] - bar) < 1e-6 and len(m.downbeats) == 9
    assert m.sections[1].start == pytest.approx(bar)


def test_beat_tracker_recovers_tempo_and_downbeats(tmp_path):
    bpm = 112.0
    m = compose("pop", plan_sections(30, bpm, 0, 1, 1), bpm, seed=4)
    path = tmp_path / "song.wav"
    ffmpeg.write_wav(str(path), m.audio)
    r = analyze_music(str(path))
    assert abs(r.bpm - bpm) < 1.5
    per = 60 / bpm
    err = np.abs(((r.beats + per / 2) % per) - per / 2)
    assert np.median(err) < 0.03
    bar = 4 * per
    derr = np.abs(((r.downbeats + bar / 2) % bar) - bar / 2)
    assert np.mean(derr < 0.06) > 0.8
