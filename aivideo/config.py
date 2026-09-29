"""User-facing settings for one render."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

ASPECTS = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}

QUALITY = {
    # scale of the 1080p canvas, x264 crf, x264 preset
    "draft": {"scale": 0.5, "crf": 25, "preset": "veryfast"},
    "standard": {"scale": 1.0, "crf": 19, "preset": "fast"},
    "high": {"scale": 1.0, "crf": 16, "preset": "slow"},
}


@dataclass
class Settings:
    inputs: list = field(default_factory=list)
    output: str = "output.mp4"
    style: str = "auto"                 # auto | viral | vlog | cinematic | memories | shorts | lofi | path.json
    aspect: str = "auto"                # auto | 16:9 | 9:16 | 1:1 | 4:5
    fps: int = 30
    quality: str = "standard"           # draft | standard | high
    duration: float | None = None       # target length in seconds (None = automatic)
    title: str | None = None            # None = AI generated
    subtitle: str | None = None
    outro_text: str | None = None
    music: str = "auto"                 # auto (AI composed) | none | path to an audio file
    music_genre: str | None = None      # override the style's genre: edm|pop|cinematic|piano|lofi|acoustic
    music_volume: float = 1.0
    original_audio: float | None = None  # gain of camera audio in montage clips (None = automatic)
    captions: str = "auto"              # auto | speech | story | off
    intro: bool = True
    outro: bool = True
    sfx: bool = True
    thumbnail: bool = True
    order: str = "auto"                 # auto | time | name | shuffle
    lang: str = "ko"
    seed: int | None = None
    workers: int = 0                    # 0 = automatic
    use_llm: bool = True                # use Claude when an API key is configured
    llm_model: str = field(default_factory=lambda: os.environ.get("AIVIDEO_CLAUDE_MODEL", "claude-opus-5-5"))
    transcribe: bool = True             # speech-to-text when faster-whisper / whisper is installed
    whisper_model: str = field(default_factory=lambda: os.environ.get("AIVIDEO_WHISPER_MODEL", "small"))
    keep_temp: bool = False
    verbose: bool = False
    quiet: bool = False                 # only warnings on the console (CLI progress bar mode)

    def resolution(self, aspect: str) -> tuple[int, int]:
        w, h = ASPECTS.get(aspect, ASPECTS["16:9"])
        scale = QUALITY.get(self.quality, QUALITY["standard"])["scale"]
        return int(round(w * scale / 2) * 2), int(round(h * scale / 2) * 2)

    def encoder(self) -> dict:
        return QUALITY.get(self.quality, QUALITY["standard"])

    def to_dict(self) -> dict:
        return asdict(self)
