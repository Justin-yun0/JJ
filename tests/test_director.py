from datetime import datetime, timedelta

import numpy as np
import pytest

from aivideo.audio.composer import pick_bpm
from aivideo.audio.playlist import SongSpec, compose_songs, join_songs
from aivideo.config import Settings
from aivideo.director import Director, Plan, group_words
from aivideo.media import MediaItem
from aivideo.styles import STYLE_NAMES, customize, get_style


class QuickMusic:
    """Music factory stub: real composer, short and deterministic, sequential."""

    tail = 2.4
    mode = "generate"

    def __init__(self, genre="pop", bpm=112.0):
        self.genre, self.bpm = genre, bpm

    def bpm_hint(self):
        return self.bpm

    def song_plan(self, n):
        return [(self.genre, self.bpm + 6 * k) for k in range(n)]

    def render(self, specs):
        songs = [SongSpec(seed=3, **sp) for sp in specs]
        res = compose_songs(songs, workers=1)
        music = res[0] if len(res) == 1 else join_songs(songs, res, self.tail)
        return music, music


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


def long_items(n_img=90, n_vid=6, days=3):
    base = datetime(2025, 7, 1, 8)
    rng = np.random.default_rng(0)
    out = []
    for k in range(n_img):
        day = k * days // n_img
        ts = base + timedelta(days=day, minutes=int((k % (n_img // days)) * 9))
        portrait = k % 10 in (3, 4)
        out.append(MediaItem(id=k, path=f"/x/img{k}.jpg", kind="image", width=3000 if portrait else 4000,
                             height=4000 if portrait else 3000, timestamp=ts, ts_source="exif",
                             score=float(rng.uniform(0.3, 0.9)), mean_rgb=tuple(rng.uniform(0.2, 0.7, 3))))
    for k in range(n_vid):
        dur = 40.0 if k % 2 == 0 else 14.0
        times = list(np.arange(0, dur, 0.5))
        it = MediaItem(id=n_img + k, path=f"/x/vid{k}.mp4", kind="video", width=1920, height=1080, duration=dur,
                       fps=30, has_audio=True, timestamp=base + timedelta(days=k % days, hours=2 + k), ts_source="meta",
                       sample_times=times, sample_scores=[0.5 + 0.3 * np.sin(t) for t in times],
                       sample_hashes=[k * 7 + int(t) for t in times], score=0.6, motion=0.01)
        if k == 1:
            words = [{"start": 1.0 + 0.5 * i, "end": 1.4 + 0.5 * i, "word": w} for i, w in enumerate("와 여기 진짜 대박이다!".split())]
            it.speech = [{"start": 1.0, "end": 3.0, "text": "와 여기 진짜 대박이다!", "words": words}]
            it.speech_ratio = 0.4
        out.append(it)
    return out


def _check_invariants(tl):
    counts = active_counts(tl)
    assert min(counts) >= 1 and max(counts) <= 2
    ids = {c.id: c for c in tl.clips}
    for tr in tl.transitions:
        assert ids[tr.a].end >= tr.end - 1e-6 and ids[tr.b].start <= tr.start + 1e-6
    for ev in tl.texts:
        assert 0 <= ev.start < ev.end <= tl.duration + 1e-6


def test_long_chaptered_edit_changes_songs_and_uses_cards():
    st = customize(get_style("travel"), Settings(style="travel", duration=420, endscreen=10))
    s = Settings(style="travel", duration=420, endscreen=10)
    plan = Plan(title="여행", outro_text="감사합니다", outro_sub="구독")
    d = Director(long_items(), st, s, plan, np.random.default_rng(0), 1920, 1080)
    tl, music = d.build(QuickMusic("acoustic", 110.0))
    assert 330 <= tl.duration <= 470
    assert [c["title"] for c in tl.chapters] == ["DAY 1", "DAY 2", "DAY 3"]
    assert sum(1 for c in tl.clips if c.role == "bumper") == 3
    assert len(tl.meta["songs"]) >= 3                       # a new song every ~100 s
    assert tl.music_offset > 0 and tl.clips[0].effects.get("teaser")   # spoken cold open before the music
    assert any(c.effects.get("timelapse") for c in tl.clips)
    assert any(ev.kind == "endscreen" for ev in tl.texts)
    beats = np.asarray(tl.beats)
    for c in tl.clips:
        if c.role in ("body", "bumper") and not c.speech:
            assert np.min(np.abs(beats - c.body_start)) < 1e-6
    _check_invariants(tl)


def test_photo_runs_become_collages_and_montages():
    st = get_style("vlog")
    st.collage, st.montage = 1.0, 1.0
    items = long_items(40, 0, 1)
    for k, it in enumerate(items[:6]):             # a run of portrait photos
        it.width, it.height = 3000, 4000
    d = Director(items, st, Settings(style="vlog"), Plan(title="t", outro_text="o"), np.random.default_rng(1), 1920, 1080)
    tl, _ = d.build(QuickMusic("pop", 112.0))
    collages = [c for c in tl.clips if c.kind == "collage"]
    assert collages and all(2 <= len(c.cells) <= 3 for c in collages)
    assert any(c.effects.get("montage") for c in tl.clips)
    _check_invariants(tl)


def test_folder_and_user_chapter_names(tmp_path):
    items = long_items(24, 0, 1)
    for k, it in enumerate(items):
        folder = tmp_path / ("1일차 공항" if k < 12 else "2일차 바다")
        it.path = str(folder / f"img{k}.jpg")
    folder_s = Settings(style="vlog", inputs=[str(tmp_path)], duration=90)
    d = Director(items, get_style("vlog"), folder_s, Plan(title="t"), np.random.default_rng(0), 1920, 1080)
    tl, _ = d.build(QuickMusic())
    assert [c["title"] for c in tl.chapters] == ["1일차 공항", "2일차 바다"]
    named = Settings(style="vlog", inputs=[str(tmp_path)], duration=90, chapter_names=["공항", "바다"])
    d = Director(items, get_style("vlog"), named, Plan(title="t"), np.random.default_rng(0), 1920, 1080)
    tl, _ = d.build(QuickMusic())
    assert [c["title"] for c in tl.chapters] == ["공항", "바다"]
