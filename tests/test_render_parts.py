import numpy as np
import pytest

from aivideo.render import transitions
from aivideo.render.grade import Look, clip_lut
from aivideo.render.text import render_text, wrap_text, get_font, font_path, blit


def test_korean_text_renders_with_alpha():
    img = render_text("안녕하세요 여러분", "blackhan", 60, stroke=6, shadow=0.5)
    assert img.dtype == np.float32 and img.shape[2] == 4
    assert img[..., 3].max() > 0.99


def test_wrap_balances_two_lines():
    font = get_font(font_path("gothic", "가"), 40)
    lines = wrap_text("오늘은 제주도 여행 첫날입니다 날씨가 정말 좋네요", font, 520)
    assert 2 <= len(lines) <= 3
    assert all(font.getlength(ln) <= 520 for ln in lines)


def test_blit_clips_to_frame():
    frame = np.zeros((100, 100, 3), np.uint8)
    img = np.ones((50, 50, 4), np.float32)
    blit(frame, img, 0, 0)
    assert frame[:25, :25].min() == 255 and frame[60:, 60:].max() == 0


@pytest.mark.parametrize("kind", list(transitions.TRANSITIONS))
def test_transitions_start_at_a_and_end_at_b(kind):
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)
    b = rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)
    mid = transitions.apply(kind, a, b, 0.5)
    assert mid.shape == a.shape and mid.dtype == np.uint8
    start = transitions.apply(kind, a, b, 0.0)
    end = transitions.apply(kind, a, b, 1.0)
    assert np.abs(start.astype(int) - a).mean() < 12
    assert np.abs(end.astype(int) - b).mean() < 12


def test_grade_lut_and_look():
    lut = clip_lut({"luma": 0.3, "mean_rgb": [0.4, 0.35, 0.3]}, {"contrast": 0.1, "teal_orange": 0.5, "fade": 0.03})
    assert lut.shape == (256, 1, 3)
    look = Look({"saturation": 1.2, "vignette": 0.3, "grain": 0.4, "letterbox": 2.39}, 320, 180)
    frame = np.full((180, 320, 3), 128, np.uint8)
    out = look.bars(look.apply(frame, 0))
    assert out.shape == frame.shape and out[0].max() == 0 and look.bar > 0


def test_all_templates_and_overlays_draw():
    import numpy as np

    from aivideo.render.overlays import TextLayer
    from aivideo.styles import CHAPTER_STYLES, INTRO_STYLES, OUTRO_STYLES, get_style
    from aivideo.timeline import TextEvent, Timeline

    W, H = 640, 360
    evs = [TextEvent("title", 0, 3, "제주 여행", "2026. 9. 29", template=t, extra={"ts": "2026-09-29T10:00:00"})
           for t in INTRO_STYLES]
    evs += [TextEvent("chapter", 0, 2.5, "DAY 2", "9월 30일", template=t, extra={"index": 2}) for t in CHAPTER_STYLES]
    evs += [TextEvent("outro", 0, 3, "감사합니다", "구독", template=t) for t in OUTRO_STYLES]
    evs += [TextEvent("stamp", 0, 2, "", extra={"ts": "2026-09-29T14:31:00", "rec": True}),
            TextEvent("badge", 0, 2, "▶▶ x6"), TextEvent("endscreen", 0, 3, "다음 영상에서 또 만나요")]
    for ev in evs:
        tl = Timeline(W, H, 30, 3.0)
        tl.texts = [ev]
        layer = TextLayer(tl, get_style("vlog"), W, H, "ko")
        for t in (0.05, 0.8, 1.6, 2.4):
            frame = np.full((H, W, 3), 90, np.uint8)
            layer.draw(frame, t)
        assert frame.shape == (H, W, 3)
    # something visible is drawn mid-way for every template
    tl = Timeline(W, H, 30, 3.0)
    tl.texts = [TextEvent("title", 0, 3, "제주 여행", "sub", template="minimal")]
    frame = np.full((H, W, 3), 90, np.uint8)
    TextLayer(tl, get_style("vlog"), W, H, "ko").draw(frame, 2.4)
    assert frame.max() > 200


def test_looks_and_collage_source(tmp_path):
    import cv2
    import numpy as np

    from aivideo.render.grade import Look
    from aivideo.render.sources import CollageSource
    from aivideo.styles import LOOKS
    from aivideo.timeline import Clip

    frame = np.random.default_rng(0).integers(0, 255, (180, 320, 3), dtype=np.uint8)
    for name, (_, _, vals) in LOOKS.items():
        out = Look(dict(vals), 320, 180).apply(frame.copy(), 0)
        assert out.shape == frame.shape and out.dtype == np.uint8, name
    mono = Look(dict(LOOKS["mono"][2]), 320, 180).apply(frame.copy(), 0)
    assert np.abs(mono[..., 0].astype(int) - mono[..., 1]).max() == 0
    paths = []
    for k in range(3):
        p = tmp_path / f"p{k}.jpg"
        cv2.imwrite(str(p), np.full((400, 300, 3), 60 * k + 40, np.uint8))
        paths.append(str(p))
    cells = [{"path": p, "focus": (0.5, 0.5), "subject": (0.2, 0.2, 0.8, 0.8), "src_size": (300, 400), "grade": {},
              "delay": 0.1 * k} for k, p in enumerate(paths)]
    clip = Clip(id=1, item_id=1, kind="collage", path=paths[0], start=0, end=3, cells=cells)
    src = CollageSource(clip, 640, 360, 30, lambda g: None)
    early, late = src.frame(0.0), src.frame(2.0)
    assert late.shape == (360, 640, 3) and late.std() > early.std() * 0.5


# ---------------------------------------------------------------- speed work must not change the picture

def test_rgba_warp_matches_three_channel_warp():
    import cv2

    from aivideo.render.sources import _rgb, _rgba

    rng = np.random.default_rng(3)
    canvas = cv2.resize(rng.integers(0, 255, (60, 100, 3), dtype=np.uint8), (1056, 594))
    M = np.float32([[0.93, 0, -11.37], [0, 0.93, -7.81]])
    ref = cv2.warpAffine(canvas, M, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    got = _rgb(cv2.warpAffine(_rgba(canvas), M, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    assert got.shape == ref.shape and int(np.abs(got.astype(int) - ref).max()) <= 1


def test_look_saturation_matrix_and_halation_roi():
    import cv2

    from aivideo.render.grade import Look

    rng = np.random.default_rng(5)
    f = cv2.resize(rng.integers(0, 255, (27, 48, 3), dtype=np.uint8), (480, 270))
    for sat in (0.0, 0.8, 1.25):
        g = cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        ref = g if sat == 0 else cv2.addWeighted(f, sat, g, 1 - sat, 0)
        got = Look({"saturation": sat}, 480, 270).apply(f.copy(), 0)
        assert int(np.abs(got.astype(int) - ref).max()) <= 1
    look = Look({"halation": 0.8}, 480, 270)
    dark = (f // 3).astype(np.uint8)
    assert np.array_equal(look.apply(dark.copy(), 0), dark)                  # nothing bright: untouched
    bright = dark.copy()
    bright[100:140, 200:260] = 255
    out = look.apply(bright.copy(), 0)
    assert out[120, 230].tolist() == [255, 255, 255] and out[90, 230, 0] > bright[90, 230, 0]   # glow spills out
    assert np.array_equal(out[:40, :80], bright[:40, :80])                    # far corners untouched


def test_chunk_bounds_cover_the_video_and_snap_to_cuts():
    from aivideo.render.compositor import chunk_bounds
    from aivideo.timeline import Timeline

    class C:
        def __init__(self, s, e):
            self.start, self.end = s, e

    tl = Timeline.__new__(Timeline)
    tl.fps, tl.clips = 30, [C(k * 4.0, k * 4.0 + 4.0) for k in range(30)]    # hard cuts every 4 s
    tl.duration = 120.0
    b = chunk_bounds(tl, 3)
    assert b[0] == 0 and b[-1] == 3600 and all(y > x for x, y in zip(b, b[1:]))
    assert 4 <= len(b) - 1 <= 12
    assert all(x % 120 == 0 for x in b[1:-1])                                # every boundary on a cut


def test_emoji_stickers_and_transition_animations():
    from aivideo.ai.request import parse_request
    from aivideo.render import fx
    from aivideo.timeline import TextEvent

    assert all((fx.EMOJI_DIR / f"{n}.png").exists() for n in fx.EMOJI)
    frame = np.full((360, 640, 3), 40, np.uint8)
    ev = TextEvent("sticker", 1.0, 3.0, "", extra={"emoji": "laugh", "x": 0.8, "y": 0.25, "size": 0.2, "seed": 1})
    out = frame.copy()
    fx.draw_sticker(out, ev, 1.5)
    assert np.abs(out.astype(int) - frame).sum() > 10000
    for kind in fx.TFX_DRAW:
        f = {"start": 0.0, "end": 1.0, "kind": kind, "seed": 3, "emojis": ["fire", "party"]}
        assert not np.array_equal(fx.TFX_DRAW[kind](frame.copy(), 0.5, f, fx.DEFAULT_PALETTE), frame), kind
    s = parse_request("이모지 많이 넣고 전환 효과 화려하게", "ko").to_dict()["settings"]
    assert s["stickers"] is True and s["transition_fx"] is True
    assert parse_request("이모지 없이", "ko").to_dict()["settings"]["stickers"] is False
    from aivideo.youtube.emoji import emoji_stats
    st = emoji_stats(["도쿄 여행 🗼✨", "오사카 먹방", "후쿠오카 🍜 브이로그"])
    assert abs(st["emoji_share"] - 0.667) < 0.01 and "✨" in st["emojis"]


def test_caption_variety_and_creator_edits():
    from types import SimpleNamespace

    from aivideo.ai.request import parse_request
    from aivideo.render import fx
    from aivideo.render.overlays import TextLayer
    from aivideo.styles import get_style
    from aivideo.timeline import TextEvent

    evs = [TextEvent("story", k * 3.0, k * 3.0 + 2.5, f"오늘의 기록 {k}번째 장면") for k in range(8)]
    tl = SimpleNamespace(texts=list(evs), width=640, height=360, duration=30.0, clips=[], transitions=[], meta={})
    assert fx.vary_captions(tl, "viral", None, seed=1) == 8
    poses = [e.extra["pos"] for e in tl.texts]
    assert len(set(poses)) == 4 and all(a != b for a, b in zip(poses, poses[1:]))
    layer = TextLayer(tl, get_style("viral"), 640, 360)
    for e in tl.texts:
        frame = np.zeros((360, 640, 3), np.uint8)
        layer.draw(frame, e.start + 0.8)
        assert frame.any(), e.extra
    k0, k1 = f"story:{tl.texts[0].start:.2f}", f"story:{tl.texts[1].start:.2f}"
    assert fx.apply_caption_edits(tl, {k0: "직접 쓴 자막", k1: ""}) == 2
    assert tl.texts[0].text == "직접 쓴 자막" and len(tl.texts) == 7
    assert parse_request("자막 다양하게", "ko").to_dict()["settings"]["caption_variety"] is True
