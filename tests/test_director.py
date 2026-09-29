from datetime import datetime, timedelta

import numpy as np
import pytest

from aivideo.audio.composer import compose, pick_bpm, sections_from_bars
from aivideo.config import Settings
from aivideo.director import Director, Plan, group_words
from aivideo.media import MediaItem
from aivideo.styles import STYLE_NAMES, get_style


class QuickMusic:
    """Music factory stub: real composer, short and deterministic."""

    tail = 2.4

    def __init__(self, genre="pop", bpm=112.0):
        self.genre, self.bpm = genre, bpm

    def bpm_hint(self):
        return self.bpm

    def make(self, h, i, b, o):
        return compose(self.genre, sections_from_bars(h, i, b, o, self.bpm), self.bpm, seed=3)


def fake_items(n_img=9, n_vid=2):
    base = datetime(2025, 5, 1, 10)
    items = []
    for k in range(n_img):
        items.append(MediaItem(id=k, path=f"/x/img{k}.jpg", kind="image", width=4000, height=3000 if k % 3 else 4000,
                               timestamp=base + timedelta(hours=k * 5), score=0.4 + 0.05 * k,
                               faces=[[0.4, 0.3, 0.1, 0.1, 0.9]] if k % 2 else []))
    for k in range(n_vid):
        times = list(np.arange(0, 12, 0.5))
        items.append(MediaItem(id=n_img + k, path=f"/x/vid{k}.mp4", kind="video", width=1920, height=1080,
                               duration=12.0, fps=30, has_audio=True, timestamp=base + timedelta(hours=3 + 20 * k),
                               sample_times=times, sample_scores=[0.5 + 0.3 * np.sin(t) for t in times],
                               sample_hashes=[k * 7 + int(t) for t in times], score=0.6))
    return items


def active_counts(tl):
    counts = []
    for f in range(tl.n_frames):
        t = f / tl.fps
        counts.append(sum(1 for c in tl.clips if c.start - 1e-6 <= t < c.end))
    return counts


@pytest.mark.parametrize("style", STYLE_NAMES)
def test_edit_invariants(style):
    st = get_style(style)
    s = Settings(style=style, fps=30)
    plan = Plan(title="테스트", subtitle="2025. 5. 1", outro_text="감사합니다", captions={2: "좋은 날"})
    W, H = (1080, 1920) if st.default_aspect == "9:16" else (1920, 1080)
    d = Director(fake_items(), st, s, plan, np.random.default_rng(0), W, H)
    tl, music = d.build(QuickMusic(st.music_genre, pick_bpm(st.music_genre, np.random.default_rng(1), st.bpm)))
    assert abs(tl.duration - music.duration) < 1e-6
    counts = active_counts(tl)
    assert min(counts) >= 1, "every frame must show at least one clip"
    assert max(counts) <= 2, "never more than two clips at once"
    beats = np.asarray(music.beats)
    a, b = tl.body_range
    body = [c for c in tl.clips if c.role == "body"]
    for c in body[1:]:
        assert np.min(np.abs(beats - c.body_start)) < 1e-6, "cuts land on beats"
    for tr in tl.transitions:
        assert tr.start < tr.end
        ca = next(c for c in tl.clips if c.id == tr.a)
        cb = next(c for c in tl.clips if c.id == tr.b)
        assert ca.end >= tr.end - 1e-6 and cb.start <= tr.start + 1e-6
    for ev in tl.texts:
        assert 0 <= ev.start < ev.end <= tl.duration + 1e-6
    if st.max_duration:
        assert tl.duration <= st.max_duration + 3


def test_requested_duration_is_respected():
    st = get_style("vlog")
    s = Settings(style="vlog", duration=30)
    d = Director(fake_items(20, 1), st, s, Plan(title="t", outro_text="o"), np.random.default_rng(0), 1920, 1080)
    tl, _ = d.build(QuickMusic("pop", 112.0))
    assert 26 <= tl.duration <= 36


def test_group_words_respects_limits():
    cs = get_style("viral").caption_for_speech()
    words = [(i * 0.4, i * 0.4 + 0.3, w) for i, w in enumerate("하나 둘 셋 넷 다섯 여섯 일곱".split())]
    evs = group_words(words, cs)
    assert all(len(e.words) <= cs.max_words for e in evs)
    assert all(a.end <= b.start + 1e-9 for a, b in zip(evs, evs[1:]))
