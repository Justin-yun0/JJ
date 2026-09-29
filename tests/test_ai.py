import json
import types

import numpy as np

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
