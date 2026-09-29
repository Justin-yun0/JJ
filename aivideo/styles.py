"""Editing style presets.

Each preset encodes measurable editing patterns that are common in high-view YouTube content
(pacing, cut rhythm, caption treatment, colour, music, sound design):

* Retention editing - a cold-open hook in the first seconds, no dead air, shorter shots in the
  high-energy parts, and cuts that land on the beat.
* "Punch-in" zooms and beat bumps to keep static shots alive.
* Big, high-contrast, word-by-word captions (most mobile viewers watch muted).
* Sound design (whooshes on moving transitions, an impact on the title reveal).
* A consistent colour grade over footage from different cameras.

Presets can be customised or replaced by a JSON file produced by ``aivideo learn`` which measures
these same numbers from reference videos (see ``learn.py``).
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path


@dataclass
class CaptionStyle:
    font: str = "gothic"
    size: float = 0.052            # fraction of the frame's short side
    fill: tuple = (255, 255, 255)
    highlight: tuple | None = None  # colour of the word being spoken (karaoke), None = off
    stroke: float = 0.0            # outline width as a fraction of font size
    stroke_color: tuple = (0, 0, 0)
    shadow: float = 0.55           # drop-shadow opacity
    box: tuple | None = None       # RGBA background box
    y: float = 0.85                # vertical centre of the caption block (fraction of height)
    max_width: float = 0.84
    max_words: int = 7
    max_chars: int = 18            # per line
    max_lines: int = 2
    animation: str = "fade"        # pop | fade | slide | typewriter
    uppercase: bool = False
    letter_spacing: float = 0.0
    rotate: float = 0.0


@dataclass
class GradeStyle:
    saturation: float = 1.08
    contrast: float = 0.10
    warmth: float = 0.0
    tint: float = 0.0
    teal_orange: float = 0.0
    fade: float = 0.0
    vignette: float = 0.15
    grain: float = 0.0
    letterbox: float = 0.0         # target aspect ratio for cinematic bars, 0 = off
    exposure_normalize: float = 0.6
    wb_normalize: float = 0.35


@dataclass
class Style:
    name: str
    label: str
    description: str
    # pacing
    avg_shot: float = 2.5
    min_shot: float = 0.9
    max_shot: float = 6.0
    video_mult: float = 1.6
    energy_contrast: float = 0.45
    hook: bool = False
    punch_in: float = 0.0          # probability of a punch-in zoom at a cut
    beat_bumps: bool = False
    kb_zoom: float = 0.10          # Ken Burns zoom amount over a ~3s shot
    slow_motion: bool = False      # use high-fps sources as real slow motion
    # transitions
    transitions: dict = field(default_factory=lambda: {"cut": 50, "crossfade": 30, "whip": 20})
    transition_time: dict = field(default_factory=dict)
    big_transition: str = "flash"
    # text
    intro: str = "pop"
    title_font: str = "blackhan"
    subtitle_font: str = "gothic"
    accent: tuple = (255, 214, 0)
    captions: CaptionStyle = field(default_factory=CaptionStyle)
    speech_captions: CaptionStyle | None = None
    story_captions: str = "sparse"   # none | sparse | chapters
    outro_cta: bool = True
    # colour
    grade: GradeStyle = field(default_factory=GradeStyle)
    # sound
    music_genre: str = "pop"
    bpm: tuple = (108, 118)
    duck_db: float = -13.0
    whoosh: float = 0.5
    impact: float = 0.6
    default_aspect: str = "16:9"
    max_duration: float | None = None

    def caption_for_speech(self) -> CaptionStyle:
        return self.speech_captions or self.captions

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_TRANSITION_TIME = {
    "crossfade": 0.7, "dip_black": 0.9, "dip_white": 0.8, "flash": 0.30, "whip": 0.32, "slide": 0.45,
    "zoom_in": 0.40, "zoom_out": 0.40, "glitch": 0.28, "light_leak": 1.0, "blur_dissolve": 0.9,
}


def _viral() -> Style:
    return Style(
        name="viral", label="예능·챌린지 (바이럴)",
        description="조회수 상위 엔터테인먼트 채널형: 초반 훅, 1~2초 컷, 비트 싱크, 펀치 줌, 큰 단어 자막, 효과음.",
        avg_shot=1.7, min_shot=0.7, max_shot=3.5, video_mult=1.5, energy_contrast=0.55,
        hook=True, punch_in=0.55, beat_bumps=True, kb_zoom=0.12,
        transitions={"cut": 52, "zoom_in": 14, "whip": 16, "flash": 9, "glitch": 5, "slide": 4},
        big_transition="flash", intro="impact", title_font="blackhan", subtitle_font="blackhan",
        accent=(255, 214, 0),
        captions=CaptionStyle(font="blackhan", size=0.082, highlight=(255, 214, 0), stroke=0.13, shadow=0.6,
                              y=0.74, max_words=3, max_chars=12, max_lines=2, animation="pop"),
        story_captions="sparse",
        grade=GradeStyle(saturation=1.22, contrast=0.16, warmth=0.02, vignette=0.18),
        music_genre="edm", bpm=(124, 128), duck_db=-14.0, whoosh=0.8, impact=0.9,
    )


def _vlog() -> Style:
    return Style(
        name="vlog", label="브이로그",
        description="인기 브이로그형: 자연스러운 2~3초 컷, 휩 팬·슬라이드 전환, 손글씨 스토리 자막, 따뜻한 톤, 경쾌한 팝.",
        avg_shot=2.4, min_shot=1.0, max_shot=5.0, video_mult=1.7, energy_contrast=0.4,
        hook=False, punch_in=0.25, beat_bumps=False, kb_zoom=0.10,
        transitions={"cut": 44, "whip": 20, "slide": 13, "crossfade": 15, "zoom_in": 8},
        big_transition="whip", intro="pop", title_font="blackhan", subtitle_font="gothic",
        accent=(255, 196, 64),
        captions=CaptionStyle(font="pen", size=0.088, stroke=0.045, stroke_color=(30, 30, 30), shadow=0.85, y=0.80,
                              max_words=6, max_chars=16, max_lines=2, animation="slide", rotate=-2.0),
        speech_captions=CaptionStyle(font="gothic", size=0.050, box=(0, 0, 0, 150), shadow=0.0, y=0.87,
                                     max_words=8, max_chars=20, max_lines=2, animation="fade"),
        story_captions="sparse",
        grade=GradeStyle(saturation=1.10, contrast=0.10, warmth=0.05, fade=0.02, vignette=0.14),
        music_genre="pop", bpm=(108, 116), duck_db=-14.0, whoosh=0.55, impact=0.5,
    )


def _cinematic() -> Style:
    return Style(
        name="cinematic", label="시네마틱 필름",
        description="여행·시네마틱 필름형: 2.39:1 레터박스, 틸-오렌지 그레이딩, 느린 켄번스와 디졸브, 앰비언트 스코어.",
        avg_shot=3.4, min_shot=1.6, max_shot=7.0, video_mult=1.4, energy_contrast=0.35,
        hook=False, punch_in=0.0, beat_bumps=False, kb_zoom=0.09, slow_motion=True,
        transitions={"crossfade": 42, "cut": 34, "dip_black": 10, "light_leak": 8, "blur_dissolve": 6},
        transition_time={"crossfade": 1.0, "dip_black": 1.2},
        big_transition="dip_black", intro="cinematic", title_font="bebas", subtitle_font="myeongjo",
        accent=(236, 200, 150),
        captions=CaptionStyle(font="myeongjo", size=0.036, shadow=0.7, y=0.935, max_words=9, max_chars=24,
                              max_lines=1, animation="fade", letter_spacing=0.06),
        story_captions="sparse", outro_cta=False,
        grade=GradeStyle(saturation=1.02, contrast=0.16, warmth=0.0, teal_orange=0.55, fade=0.035, vignette=0.28,
                         grain=0.35, letterbox=2.39),
        music_genre="cinematic", bpm=(82, 90), duck_db=-12.0, whoosh=0.35, impact=0.8,
    )


def _memories() -> Style:
    return Style(
        name="memories", label="추억·가족·웨딩",
        description="감성 추억 영상형: 부드러운 디졸브와 라이트릭, 따뜻하고 포근한 톤, 피아노·스트링 음악, 잔잔한 자막.",
        avg_shot=3.0, min_shot=1.5, max_shot=6.0, video_mult=1.5, energy_contrast=0.3,
        hook=False, punch_in=0.0, beat_bumps=False, kb_zoom=0.11, slow_motion=True,
        transitions={"crossfade": 50, "light_leak": 18, "cut": 18, "blur_dissolve": 8, "dip_white": 6},
        transition_time={"crossfade": 1.1, "light_leak": 1.2},
        big_transition="light_leak", intro="soft", title_font="myeongjo", subtitle_font="dohyeon",
        accent=(255, 226, 190),
        captions=CaptionStyle(font="dohyeon", size=0.060, stroke=0.03, stroke_color=(40, 30, 25), shadow=0.8, y=0.84,
                              max_words=7, max_chars=18, animation="fade"),
        speech_captions=CaptionStyle(font="gothic", size=0.048, shadow=0.8, stroke=0.06, y=0.88,
                                     max_words=8, max_chars=20, animation="fade"),
        story_captions="sparse", outro_cta=False,
        grade=GradeStyle(saturation=1.03, contrast=0.06, warmth=0.07, fade=0.04, vignette=0.2, grain=0.12),
        music_genre="piano", bpm=(70, 76), duck_db=-12.0, whoosh=0.0, impact=0.25,
    )


def _shorts() -> Style:
    return Style(
        name="shorts", label="쇼츠·릴스 (세로)",
        description="유튜브 쇼츠/릴스형 9:16: 첫 1초 훅, 1.3초 초고속 컷, 화면 중앙 대형 자막, 60초 이내.",
        avg_shot=1.35, min_shot=0.6, max_shot=3.0, video_mult=1.6, energy_contrast=0.5,
        hook=True, punch_in=0.5, beat_bumps=True, kb_zoom=0.13,
        transitions={"cut": 56, "zoom_in": 16, "whip": 14, "flash": 8, "glitch": 6},
        big_transition="zoom_in", intro="shorts", title_font="blackhan", subtitle_font="blackhan",
        accent=(255, 214, 0),
        captions=CaptionStyle(font="blackhan", size=0.095, highlight=(255, 214, 0), stroke=0.14, shadow=0.6,
                              y=0.66, max_words=3, max_chars=10, max_lines=2, animation="pop"),
        story_captions="sparse",
        grade=GradeStyle(saturation=1.2, contrast=0.15, warmth=0.02, vignette=0.12),
        music_genre="edm", bpm=(126, 130), duck_db=-14.0, whoosh=0.75, impact=0.85,
        default_aspect="9:16", max_duration=59.0,
    )


def _lofi() -> Style:
    return Style(
        name="lofi", label="감성 데일리 (로파이)",
        description="감성 일상 기록형: 필름 느낌의 색감과 그레인, 여유로운 컷, 손글씨 자막, 로파이 비트.",
        avg_shot=2.8, min_shot=1.3, max_shot=6.0, video_mult=1.5, energy_contrast=0.3,
        hook=False, punch_in=0.0, beat_bumps=False, kb_zoom=0.08,
        transitions={"cut": 42, "crossfade": 36, "slide": 10, "dip_black": 6, "blur_dissolve": 6},
        big_transition="crossfade", intro="typewriter", title_font="pen", subtitle_font="gothic",
        accent=(250, 232, 200),
        captions=CaptionStyle(font="pen", size=0.082, stroke=0.04, stroke_color=(30, 30, 30), shadow=0.8, y=0.82,
                              max_words=6, max_chars=16, animation="typewriter"),
        speech_captions=CaptionStyle(font="gothic", size=0.048, box=(0, 0, 0, 140), shadow=0.0, y=0.87,
                                     max_words=8, max_chars=20, animation="fade"),
        story_captions="sparse", outro_cta=False,
        grade=GradeStyle(saturation=0.9, contrast=0.05, warmth=0.06, tint=0.02, fade=0.07, vignette=0.24,
                         grain=0.5),
        music_genre="lofi", bpm=(80, 86), duck_db=-12.0, whoosh=0.0, impact=0.0,
    )


_FACTORIES = {"viral": _viral, "vlog": _vlog, "cinematic": _cinematic, "memories": _memories,
              "shorts": _shorts, "lofi": _lofi}

STYLE_NAMES = list(_FACTORIES)


def list_styles() -> list[Style]:
    return [f() for f in _FACTORIES.values()]


def _merge(obj, data: dict):
    for f in fields(obj):
        if f.name not in data:
            continue
        val = data[f.name]
        cur = getattr(obj, f.name)
        if is_dataclass(cur) and isinstance(val, dict):
            _merge(cur, val)
        elif f.name in ("captions", "speech_captions") and isinstance(val, dict):
            cs = CaptionStyle()
            _merge(cs, val)
            setattr(obj, f.name, cs)
        elif isinstance(cur, tuple) and isinstance(val, list):
            setattr(obj, f.name, tuple(val))
        else:
            setattr(obj, f.name, val)
    # JSON turns tuples into lists - normalise colour fields
    for f in fields(obj):
        v = getattr(obj, f.name)
        if isinstance(v, list) and f.name not in ("transitions",):
            setattr(obj, f.name, tuple(v))
    return obj


def get_style(name: str) -> Style:
    """Return a preset by name, or load a custom style JSON (as written by ``aivideo learn``)."""
    if name in _FACTORIES:
        return _FACTORIES[name]()
    path = Path(name)
    if path.suffix.lower() == ".json" and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        base = _FACTORIES.get(data.get("base", "vlog"), _vlog)()
        style = _merge(copy.deepcopy(base), data.get("style", data))
        style.name = data.get("name", path.stem)
        return style
    raise ValueError(f"알 수 없는 스타일: {name} (사용 가능: {', '.join(STYLE_NAMES)} 또는 .json 파일)")
