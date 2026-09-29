"""Edit decision list: everything the renderer and mixer need, fully serialisable to JSON."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class Motion:
    kind: str = "zoom_in"        # zoom_in | zoom_out | pan | static
    z0: float = 1.0
    z1: float = 1.08
    x0: float = 0.5              # view centre in canvas coordinates (0-1)
    y0: float = 0.5
    x1: float = 0.5
    y1: float = 0.5
    ease: str = "smooth"
    punch: float = 0.0           # extra zoom at the first frames, decays quickly ("punch-in")
    punch_time: float = 0.24
    rotate: float = 0.0          # degrees at start, eases to 0 (used for playful styles)
    shake: float = 0.0           # handheld camera shake amplitude (fraction of the frame)


@dataclass
class Clip:
    id: int
    item_id: int
    kind: str                    # image | video | collage
    path: str
    start: float
    end: float
    src_start: float = 0.0
    speed: float = 1.0
    fit: str = "cover"           # cover | blur | pan
    focus: tuple = (0.5, 0.45)
    subject: tuple = (0.2, 0.2, 0.8, 0.8)
    src_size: tuple = (1920, 1080)
    motion: Motion = field(default_factory=Motion)
    role: str = "body"           # hook | intro | body | bumper | outro
    audio_gain: float = 0.0
    speech: bool = False
    grade: dict = field(default_factory=dict)
    effects: dict = field(default_factory=dict)
    body_start: float = 0.0      # nominal (pre-transition) cut-in time
    body_end: float = 0.0
    cells: list = field(default_factory=list)   # collage: [{path, focus, subject, src_size, grade, delay}]
    chapter: int = 0

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Transition:
    kind: str
    start: float
    end: float
    a: int
    b: int
    direction: int = 1

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class TextEvent:
    kind: str                    # speech | story | title | chapter | outro | hook | stamp | badge | endscreen
    start: float
    end: float
    text: str
    sub: str = ""
    words: list = field(default_factory=list)   # [(start, end, word)] for karaoke highlighting
    template: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class SfxEvent:
    time: float
    kind: str                    # whoosh | impact | soft | pop | glitch
    gain: float = 0.6
    duration: float = 0.45
    direction: int = 1


@dataclass
class Timeline:
    width: int
    height: int
    fps: int
    duration: float
    clips: list = field(default_factory=list)
    transitions: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    sfx: list = field(default_factory=list)
    style: str = "vlog"
    grade: dict = field(default_factory=dict)
    captions_style: dict = field(default_factory=dict)
    speech_captions_style: dict = field(default_factory=dict)
    title_style: dict = field(default_factory=dict)
    speech_spans: list = field(default_factory=list)
    bumps: list = field(default_factory=list)
    beats: list = field(default_factory=list)
    body_range: tuple = (0.0, 0.0)
    chapters: list = field(default_factory=list)   # [{"start", "title", "sub"}] for YouTube descriptions
    music_offset: float = 0.0    # music starts after a natural-sound cold open
    fade_in: float = 0.0
    fade_out: float = 0.8
    meta: dict = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(round(self.duration * self.fps))

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1, default=str)
