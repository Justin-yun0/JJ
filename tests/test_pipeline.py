import json
from pathlib import Path

import pytest

from aivideo import ffmpeg
from aivideo.audio.dsp import integrated_lufs
from aivideo.config import Settings
from aivideo.media import ingest, scan_inputs
from aivideo.pipeline import create_video


def test_ingest_handles_exif_rotation_and_dates(media_dir):
    visual, audio = scan_inputs([str(media_dir)])
    items = {i.name: i for i in ingest(visual)}
    rotated = items["IMG_0002.jpg"]        # stored 3000x4000 with orientation=6 -> displayed 4000x3000
    assert (rotated.width, rotated.height) == (4000, 3000)
    assert items["IMG_0003.jpg"].height > items["IMG_0003.jpg"].width
    assert items["IMG_0000.jpg"].timestamp.year == 2025
    assert items["clip_vertical.mp4"].height > items["clip_vertical.mp4"].width


@pytest.mark.parametrize("style,aspect", [("vlog", "16:9"), ("shorts", "9:16")])
def test_end_to_end(media_dir, tmp_path, style, aspect):
    out = tmp_path / f"{style}.mp4"
    stages = []
    s = Settings(inputs=[str(media_dir)], output=str(out), style=style, aspect=aspect, quality="draft",
                 duration=16, seed=2, quiet=True, workers=2)
    res = create_video(s, lambda p, st, m: stages.append((p, st)))
    assert out.exists() and Path(res.srt).exists() and Path(res.thumbnail).exists()
    info = ffmpeg.probe(str(out))
    assert info.has_audio and info.has_video
    w, h = (960, 540) if aspect == "16:9" else (540, 960)
    assert (info.width, info.height) == (w, h)
    assert 12 <= info.duration <= 24
    audio = ffmpeg.read_audio(str(out))
    assert abs(integrated_lufs(audio) + 14) < 1.5
    progress = [p for p, _ in stages]
    assert progress == sorted(progress) and progress[-1] == 1.0
    proj = json.loads(Path(res.project).read_text(encoding="utf-8"))
    assert proj["texts"] and proj["clips"]
    assert res.title == "제주 여행"
