import json
import types

import numpy as np
import pytest

from aivideo.ai import claude, heuristics
from aivideo.config import Settings
from aivideo.styles import get_style
from test_director import fake_items


def test_heuristic_plan_is_complete(tmp_path):
    folder = tmp_path / "제주 여행"
    folder.mkdir()
    items = fake_items()
    plan = heuristics.heuristic_plan(items, get_style("vlog"), Settings(inputs=[str(folder)]), np.random.default_rng(0))
    assert plan.title == "제주 여행"
    assert plan.outro_text and plan.thumbnail_item is not None
    assert all(len(t) <= 20 for t in plan.captions.values())


def test_claude_plan_parses_and_sanitises(monkeypatch):
    items = fake_items(4, 1)
    payload = {
        "title": "제주에서 보낸 완벽한 하루 ✨", "subtitle": "2025 여름", "hook_text": "", "style": "vlog",
        "music_genre": "acoustic", "order": [3, 1, 99, 0, 2, 4, 1], "intro_id": 2, "thumbnail_id": 77,
        "thumbnail_text": "제주 브이로그", "captions": [{"id": 1, "text": "바다가 보이는 카페"}, {"id": 42, "text": "x"}],
        "chapters": [], "outro_text": "다음에 또 만나요", "youtube_title": "제주 브이로그",
        "youtube_description": "설명", "youtube_tags": ["제주", "여행"],
    }
    calls = {}

    class FakeMessages:
        def create(self, **kw):
            calls.update(kw)
            block = types.SimpleNamespace(type="text", text=json.dumps(payload, ensure_ascii=False))
            return types.SimpleNamespace(stop_reason="end_turn", content=[block])

    class FakeClient:
        def __init__(self, **kw):
            self.beta = types.SimpleNamespace(messages=FakeMessages())
            self.messages = FakeMessages()

    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    monkeypatch.setattr(claude, "available", lambda: True)
    for it in items:
        it._thumb = np.zeros((300, 400, 3), np.uint8)
    fb = heuristics.heuristic_plan(items, get_style("vlog"), Settings(), np.random.default_rng(0))
    plan = claude.claude_plan(items, get_style("vlog"), Settings(), fb)
    assert plan.source == "claude"
    assert "✨" not in plan.title
    assert sorted(plan.order) == sorted(i.id for i in items)   # unknown ids dropped, missing ids appended
    assert plan.thumbnail_item == fb.thumbnail_item            # invalid id falls back
    assert plan.captions == {1: "바다가 보이는 카페"}
    assert plan.music_genre == "acoustic"
    assert calls["model"] == "claude-opus-5-5"
    assert calls["output_config"]["format"]["type"] == "json_schema"
    images = [b for b in calls["messages"][0]["content"] if b["type"] == "image"]
    assert len(images) == len(items)


def test_claude_refusal_falls_back(monkeypatch):
    class FakeMessages:
        def create(self, **kw):
            return types.SimpleNamespace(stop_reason="refusal", content=[])

    class FakeClient:
        def __init__(self, **kw):
            self.beta = types.SimpleNamespace(messages=FakeMessages())

    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    monkeypatch.setattr(claude, "available", lambda: True)
    items = fake_items(2, 0)
    for it in items:
        it._thumb = np.zeros((300, 400, 3), np.uint8)
    assert claude.claude_plan(items, get_style("vlog"), Settings(), None) is None


class _BrokenDllFinder:
    """Simulates Windows without the C++ runtime: importing faster_whisper raises OSError (WinError 126)."""

    def find_spec(self, name, path=None, target=None):
        if name in ("faster_whisper", "whisper"):
            raise OSError("Could not find module 'C:\\x\\.venv\\Lib\\site-packages\\ctranslate2\\ctranslate2.dll' "
                          "(or one of its dependencies). Try using the full path with constructor syntax.")
        return None


def test_broken_speech_engine_never_breaks_a_video(monkeypatch, media_dir, tmp_path):
    import sys

    from aivideo.ai import transcribe
    from aivideo.pipeline import create_video

    monkeypatch.setattr(transcribe, "_BACKEND", None)
    monkeypatch.setattr(transcribe, "_BACKEND_ERROR", "")
    monkeypatch.setattr(sys, "meta_path", [_BrokenDllFinder()] + sys.meta_path)
    for mod in ("faster_whisper", "whisper"):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    assert transcribe.backend() is None                     # no exception escapes
    assert "음성 인식 구성요소" in transcribe.backend_error()
    s = Settings(inputs=[str(media_dir)], output=str(tmp_path / "v.mp4"), quality="draft", duration=8, seed=1,
                 quiet=True, youtube=False)
    res = create_video(s)
    assert (tmp_path / "v.mp4").exists()
    assert any("음성 자막 없이" in n for n in res.notes)


# ---------------------------------------------------------------- faster analysis / decoding

def _clip(path, size="1280x720", seconds=8, keyint=15, extra=()):
    import subprocess

    from aivideo import ffmpeg

    subprocess.run([ffmpeg.ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=30:d={seconds}",
                    "-c:v", "libx264", "-preset", "ultrafast", "-g", str(keyint), *extra, str(path)], check=True)
    return str(path)


def test_keyframe_sampling_uses_real_timestamps(tmp_path):
    from aivideo import ffmpeg

    dense = _clip(tmp_path / "phone.mp4", keyint=15)                  # a keyframe every 0.5 s, like phones
    times, frames = ffmpeg.sample_frames(dense, 2.0, max_side=320)
    assert len(frames) == len(times) >= 12 and frames[0].shape == (180, 320, 3)
    assert abs(times[0]) < 1e-6 and np.all(np.diff(times) > 0.3) and times[-1] <= 8.0
    sparse = _clip(tmp_path / "camera.mp4", keyint=250)                # one keyframe: decode at 2 fps instead
    info = ffmpeg.probe(sparse)
    assert ffmpeg._keyframe_samples(sparse, info, 320, 180, 2.0, 100) is None
    times, frames = ffmpeg.sample_frames(sparse, 2.0, max_side=320)
    assert len(frames) >= 14 and np.allclose(np.diff(times), 0.5)


def test_gpu_decoder_failure_falls_back_to_cpu(tmp_path, monkeypatch):
    from aivideo import ffmpeg

    path = _clip(tmp_path / "big.mp4", size="1920x1080", seconds=4, keyint=30)
    info = ffmpeg.probe(path)
    cpu = ffmpeg.FrameReader(path, 1.0, 30, 160, 90, duration=2.0, hw=False)
    ref = [cpu.frame(i).copy() for i in range(60)]
    cpu.close()
    monkeypatch.setenv(ffmpeg._HW_ENV, ffmpeg._hw_key(info))
    monkeypatch.setattr(ffmpeg, "HWACCEL_ARGS", ["-hwaccel", "no_such_accel"])       # a GPU decoder that dies
    monkeypatch.setattr(ffmpeg, "_HW_BROKEN", False)
    monkeypatch.setattr(ffmpeg, "_hw_remember", lambda *a: None)
    r = ffmpeg.FrameReader(path, 1.0, 30, 160, 90, duration=2.0)
    assert r.hw
    got = [r.frame(i).copy() for i in range(60)]
    r.close()
    assert not r.hw and ffmpeg._HW_BROKEN
    assert np.array_equal(np.array(got), np.array(ref))
    # no graphics chip here: the self test says no, and nothing is enabled
    monkeypatch.setattr(ffmpeg, "HWACCEL_ARGS", ["-hwaccel", "no_such_accel"])
    assert ffmpeg._hw_selftest(path, info) is False


def test_encoder_choice_and_gpu_test_harness(monkeypatch):
    from aivideo import ffmpeg

    base = {"crf": 18, "preset": "veryfast", "gpu": True}
    monkeypatch.setenv("AIVIDEO_HWENC", "off")
    assert ffmpeg.pick_encoder(base, 1920, 1080, 30, 3) == {"codec": "libx264", "crf": 18, "preset": "veryfast"}
    monkeypatch.delenv("AIVIDEO_HWENC")
    assert ffmpeg.pick_encoder({**base, "gpu": False}, 1920, 1080, 30, 3)["codec"] == "libx264"
    # the harness itself: a working encoder passes (checked in parallel sessions + decoded), a missing one fails
    assert ffmpeg._gpu_encode_test("libx264", 2, 640, 360, 30) is True
    assert ffmpeg._gpu_encode_test("h264_not_here", 2, 640, 360, 30) is False
    assert "-cq" in ffmpeg.encoder_args({"codec": "h264_nvenc", "bitrate": 15000}, 30)
    assert "nv12" in " ".join(ffmpeg.encoder_args({"codec": "h264_qsv", "bitrate": 15000}, 30))


def test_analysis_cache_follows_content_not_folder(tmp_path, media_dir, monkeypatch):
    import shutil

    from aivideo import analysis
    from aivideo.media import ingest

    src = sorted(media_dir.rglob("IMG_0000.jpg"))[0]
    a, b = tmp_path / "a", tmp_path / "b" / "copy"
    a.mkdir()
    b.mkdir(parents=True)
    shutil.copy(src, a / "x.jpg")
    shutil.copy(src, b / "renamed.jpg")
    first = ingest([a / "x.jpg"])
    analysis.analyze_items(first)
    calls = []
    monkeypatch.setattr(analysis, "analyze_image", lambda item: calls.append(item))
    again = ingest([b / "renamed.jpg"])
    analysis.analyze_items(again)
    assert calls == [] and again[0].score == first[0].score and again[0].dhash == first[0].dhash


def test_heic_photos_get_a_fast_copy(tmp_path):
    pillow_heif = pytest.importorskip("pillow_heif")
    from PIL import Image

    from aivideo.media import ensure_proxy, load_image, proxy_path

    rng = np.random.default_rng(2)
    img = Image.fromarray(np.kron(rng.integers(0, 255, (30, 40, 3), dtype=np.uint8), np.ones((40, 40, 1), np.uint8)))
    path = tmp_path / "IMG_0001.HEIC"
    pillow_heif.from_pillow(img).save(str(path), quality=90)
    assert proxy_path(path) is not None and not proxy_path(path).exists()
    direct = load_image(str(path), max_side=800)
    ensure_proxy(str(path))
    assert proxy_path(path).exists()
    fast = load_image(str(path), max_side=800)
    assert fast.shape == direct.shape and float(np.abs(fast.astype(int) - direct).mean()) < 3
    assert proxy_path(tmp_path / "a.jpg") is None                         # JPEGs are already fast


def test_creator_date_moves_trip_days_and_fixes_file_dates():
    from datetime import datetime

    from aivideo.media import MediaItem, shift_dates
    from aivideo.web.app import clean_options

    def it(k, ts, src):
        return MediaItem(id=k, path=f"/x/{k}.jpg", kind="image", timestamp=ts, ts_source=src)

    items = [it(0, datetime(2019, 1, 1, 9, 30), "exif"), it(1, datetime(2019, 1, 2, 18, 0), "exif"),
             it(2, datetime(2026, 9, 30, 21, 5), "mtime")]           # copied file: only today's file date
    assert shift_dates(items, "2025-05-03") == (datetime(2025, 5, 3) - datetime(2019, 1, 1)).days
    assert [i.timestamp for i in items] == [datetime(2025, 5, 3, 9, 30), datetime(2025, 5, 4, 18, 0),
                                            datetime(2025, 5, 3, 21, 5)]
    assert items[2].ts_source == "user" and items[0].ts_source == "exif"
    only_file_dates = [it(0, datetime(2026, 9, 29, 10, 0), "mtime"), it(1, datetime(2026, 9, 30, 11, 0), "mtime")]
    shift_dates(only_file_dates, "2024-12-24")
    assert {i.timestamp.date().isoformat() for i in only_file_dates} == {"2024-12-24"}
    assert shift_dates(items, "not a date") == 0
    assert clean_options({"date": "2025-05-03"})["date"] == "2025-05-03"
    assert clean_options({"date": "2025-13-40"})["date"] == "" and clean_options({})["date"] == ""
