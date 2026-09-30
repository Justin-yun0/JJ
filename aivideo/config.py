"""User-facing settings for one render."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

from .styles import MAX_DURATION

ASPECTS = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}

QUALITY = {
    # scale of the 1080p canvas, x264 crf, x264 preset. "veryfast" is ~3x faster than "fast" at 1080p for a
    # barely visible difference at these CRFs, which matters for 10-minute videos. ``gpu``: the graphics
    # chip's H.264 encoder may take over when this PC has a working one (high quality always uses x264).
    "draft": {"scale": 0.5, "crf": 25, "preset": "superfast", "gpu": True},
    "standard": {"scale": 1.0, "crf": 18, "preset": "veryfast", "gpu": True},
    "high": {"scale": 1.0, "crf": 16, "preset": "medium", "gpu": False},
}


@dataclass
class Settings:
    inputs: list = field(default_factory=list)
    output: str = "output.mp4"
    style: str = "auto"                 # auto | a preset name (see styles.STYLE_NAMES) | path.json
    aspect: str = "auto"                # auto | 16:9 | 9:16 | 1:1 | 4:5
    fps: int = 30
    quality: str = "standard"           # draft | standard | high
    duration: float | None = None       # target length in seconds (None = automatic), max 600
    title: str | None = None            # None = AI generated
    date: str | None = None             # YYYY-MM-DD: first shooting day (fixes wrong/missing capture dates)
    subtitle: str | None = None
    outro_text: str | None = None
    music: str = "auto"                 # auto (AI composed) | none | path to an audio file
    folder_music: bool = True           # music=auto: use an audio file found among the inputs
    music_genre: str | None = None      # override the style's genre: edm|pop|cinematic|piano|lofi|acoustic
    music_change: str = "auto"          # auto | single | chapter  (new song for each chapter)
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
    # --- natural-language request and YouTube learning
    request: str = ""                   # free text: "잔잔하게 3분, 인트로는 시네마틱하게, 자막 크게"
    youtube: bool = True                # learn from top YouTube videos when an API key is set
    youtube_topic: str = ""             # search topic ("" = from the request / content)
    # --- look & structure options ("auto" = the style decides; see styles.py registries)
    intro_style: str = "auto"
    hook: str = "auto"                  # auto | on | off  (cold-open highlight teaser)
    chapters: str = "auto"              # auto | day | time | scene | folder | off
    chapter_style: str = "auto"
    chapter_names: list = field(default_factory=list)
    transition_style: str = "auto"
    caption_style: str = "auto"
    caption_size: float = 1.0           # multiplier
    look: str = "auto"
    pace: float = 1.0                   # edit tempo: 0.75 slow, 1 normal, 1.3 fast
    focus: str = "auto"                 # auto | people | scenery
    outro_style: str = "auto"
    endscreen: float = 0.0              # seconds kept at the end for YouTube end-screen elements
    letterbox: bool | None = None       # None = style default
    grain: bool | None = None
    date_stamp: bool | None = None
    collage: bool | None = None
    timelapse: bool | None = None
    slow_motion: bool | None = None
    stickers: bool | None = None         # emoji stickers (None = style + YouTube trend)
    transition_fx: bool | None = None    # animations over cuts (None = style default)
    caption_variety: bool | None = None  # captions change position/animation/size (None = style)
    caption_edits: dict = field(default_factory=dict)   # "kind:start" -> text the creator wrote ("" = remove)
    keep_temp: bool = False
    verbose: bool = False
    quiet: bool = False                 # only warnings on the console (CLI progress bar mode)

    def __post_init__(self):
        if self.duration is not None:
            self.duration = float(min(MAX_DURATION, max(5.0, self.duration)))

    def resolution(self, aspect: str) -> tuple[int, int]:
        w, h = ASPECTS.get(aspect, ASPECTS["16:9"])
        scale = QUALITY.get(self.quality, QUALITY["standard"])["scale"]
        return int(round(w * scale / 2) * 2), int(round(h * scale / 2) * 2)

    def encoder(self) -> dict:
        return QUALITY.get(self.quality, QUALITY["standard"])

    def to_dict(self) -> dict:
        return asdict(self)
