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
