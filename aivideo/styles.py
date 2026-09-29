"""Editing styles and every user-selectable option (intro, chapter breaks, transitions, captions, looks).

A *style* is a coherent bundle of editing decisions modelled on high-view YouTube content:

* Retention editing - an optional cold-open teaser, no dead air, shorter shots in high-energy
  parts, cuts that land on the beat, punch-in zooms on static shots.
* Vlog structure - a title card, chapter breaks ("중간 넘김") between days/places/times of day,
  a new song per chapter on long videos, natural sound kept under talking parts.
* Caption treatments people know from Korean YouTube: minimal white text, handwriting, bold
  variety-show (예능) captions, boxed subtitles, cinema subtitles, sticker bubbles.
* Colour "looks": warm, film (Portra / Fuji), cool & clear, moody teal-orange, vintage,
  black & white, vivid, pastel and a Y2K camcorder look.

Every dimension can be overridden individually (web UI, CLI flags, or a natural-language
request) through :func:`customize`. Presets can also be loaded from a JSON file written by
``aivideo learn`` (measured from reference videos).
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

MAX_DURATION = 600.0           # 10 minutes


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
    animation: str = "fade"        # pop | fade | slide | typewriter | rise
    uppercase: bool = False
    letter_spacing: float = 0.0
    rotate: float = 0.0
    glow: float = 0.0              # neon glow strength
    glow_color: tuple | None = None


@dataclass
class GradeStyle:
    saturation: float = 1.08
    contrast: float = 0.10
    warmth: float = 0.0
    tint: float = 0.0              # + magenta / - green
    teal_orange: float = 0.0
    fade: float = 0.0              # lifted blacks
    exposure: float = 0.0          # + brighter / - darker
    vignette: float = 0.15
    grain: float = 0.0
    halation: float = 0.0          # film highlight glow
    camcorder: float = 0.0         # DV/VHS softness, chroma bleed and scanlines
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
    hook: bool = False             # cold-open teaser before the title
    punch_in: float = 0.0          # probability of a punch-in zoom at a cut
    beat_bumps: bool = False
    kb_zoom: float = 0.10          # Ken Burns zoom amount over a ~3s shot
    slow_motion: bool = False      # use high-fps sources as real slow motion
    collage: float = 0.5           # tendency to show runs of portrait photos as split screens
    montage: float = 0.25          # tendency to flash bursts of photos on the beat ("photo dump")
    timelapse: bool = False        # long walking/driving clips become fast-forward shots
    handheld: float = 0.0          # subtle camera shake (camcorder feel)
    # transitions
    transitions: dict = field(default_factory=lambda: {"cut": 50, "crossfade": 30, "whip": 20})
    transition_time: dict = field(default_factory=dict)
    big_transition: str = "flash"
    # structure
    intro: str = "pop"
    chapter_style: str = "card"    # see CHAPTER_STYLES
    chapter_transition: str = "dip_black"
    outro_style: str = "thanks"    # see OUTRO_STYLES
    date_stamp: bool = False
    # text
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
    genres: tuple = ()             # palette used when the music changes per chapter
    bpm: tuple = (108, 118)
    duck_db: float = -13.0
    whoosh: float = 0.5
    impact: float = 0.6
    default_aspect: str = "16:9"
    max_duration: float | None = None
    # labels of the option presets this style uses (shown in the UI)
    caption_preset: str = ""
    look: str = ""
    transition_set: str = ""

    def caption_for_speech(self) -> CaptionStyle:
        return self.speech_captions or self.captions

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_TRANSITION_TIME = {
    "crossfade": 0.7, "dip_black": 0.9, "dip_white": 0.8, "flash": 0.30, "whip": 0.32, "slide": 0.45,
    "zoom_in": 0.40, "zoom_out": 0.40, "glitch": 0.28, "light_leak": 1.0, "blur_dissolve": 0.9,
    "film_burn": 0.8, "spin": 0.42, "wipe": 0.55, "iris": 0.6, "luma_fade": 0.9, "push_up": 0.45,
    "rgb_split": 0.34,
}

# ---------------------------------------------------------------------------------------------
# option registries: key -> (label, description). "auto" always means "the style decides".

INTRO_STYLES = {
    "pop": ("팝 타이틀", "형광펜 바가 쓱 지나가며 제목 등장 (예능·브이로그)"),
    "minimal": ("미니멀 브이로그", "작고 깔끔한 제목과 날짜 - 감성 브이로그 대표 인트로"),
    "handwriting": ("손글씨", "손으로 쓰듯 제목이 써지는 감성 인트로"),
    "montage": ("하이라이트 몽타주", "비트에 맞춰 사진이 빠르게 넘어가다 제목 등장 (여행)"),
    "cinematic": ("시네마틱", "레터박스와 넓은 자간의 영화 타이틀"),
    "magazine": ("매거진", "잡지 표지처럼 큰 제목과 VOL 표기"),
    "split": ("오프닝 커튼", "화면이 위아래로 열리며 제목 등장"),
    "film": ("필름", "필름 프레임·빛 번짐과 타자기 제목"),
    "camcorder": ("캠코더", "REC·타임코드·날짜가 보이는 Y2K 캠코더 감성"),
    "impact": ("임팩트", "쾅! 크게 박히는 제목 (예능·챌린지)"),
    "soft": ("화이트 페이드", "하얗게 밝아지며 떠오르는 제목 (추억·웨딩)"),
    "typewriter": ("타자기", "한 글자씩 타이핑되는 제목"),
    "shorts": ("쇼츠 상단 제목", "세로 영상 위쪽에 고정되는 제목"),
}

CHAPTER_STYLES = {
    "card": ("타이틀 카드", "장면이 바뀔 때 1~2초 챕터 화면 (여행 브이로그)"),
    "lowerthird": ("하단 자막바", "영상 위 왼쪽 아래에 챕터 이름"),
    "minimal": ("미니멀", "가운데 작은 글씨와 얇은 선"),
    "number": ("넘버링", "큰 숫자 01·02와 챕터 이름 (매거진풍)"),
    "bold": ("예능 카드", "컬러 화면에 큰 글씨가 쾅 (예능 브이로그)"),
    "stamp": ("날짜·시간 스탬프", "캠코더처럼 날짜와 시각 표시"),
    "film": ("필름 번", "빛 번짐 전환과 타자기 챕터 제목"),
}
CHAPTER_CARD_STYLES = {"card", "number", "bold", "film"}      # these insert a short full-screen card

CHAPTER_MODES = {
    "auto": ("자동", "날짜·시간 간격·장면 변화를 보고 AI가 나눔"),
    "day": ("날짜별", "DAY 1, DAY 2 ..."),
    "time": ("시간대별", "아침 · 점심 · 오후 · 저녁 · 밤"),
    "scene": ("장면별", "장소·분위기가 바뀌는 곳마다"),
    "folder": ("폴더별", "하위 폴더 이름을 챕터 제목으로"),
    "off": ("나누지 않음", "챕터 없이 한 흐름으로"),
}

OUTRO_STYLES = {
    "thanks": ("감사 인사", "'시청해주셔서 감사합니다'"),
    "subscribe": ("구독 유도", "감사 인사 + 구독·좋아요 버튼"),
    "simple": ("간단히", "'끝' 같은 짧은 마무리"),
    "continue": ("다음 편 예고", "'다음 편에 계속' 마무리"),
}

TRANSITION_SETS = {
    "cut": {"label": "깔끔한 컷", "description": "컷 위주, 필요한 곳만 부드럽게 (일상·인터뷰)",
            "weights": {"cut": 80, "crossfade": 14, "dip_black": 6}, "big": "dip_black"},
    "smooth": {"label": "부드럽게", "description": "디졸브·블러·빛 페이드 (감성·추억)",
               "weights": {"crossfade": 38, "blur_dissolve": 16, "luma_fade": 14, "dip_black": 6, "cut": 26},
               "big": "dip_black"},
    "dynamic": {"label": "역동적으로", "description": "휩 팬·줌·스핀·슬라이드 (여행·예능)",
                "weights": {"cut": 34, "whip": 18, "zoom_in": 14, "spin": 8, "slide": 10, "flash": 8,
                            "rgb_split": 4, "wipe": 4}, "big": "zoom_in"},
    "film": {"label": "필름 감성", "description": "필름 번·빛샘·디졸브 (필름·빈티지)",
             "weights": {"cut": 32, "crossfade": 24, "film_burn": 18, "light_leak": 14, "dip_black": 6,
                         "blur_dissolve": 6}, "big": "film_burn"},
    "glitch": {"label": "글리치 · Y2K", "description": "글리치·RGB 분리·플래시",
               "weights": {"cut": 42, "glitch": 20, "rgb_split": 16, "flash": 12, "zoom_in": 10}, "big": "glitch"},
    "mixed": {"label": "다양하게", "description": "여러 전환을 골고루",
              "weights": {"cut": 36, "crossfade": 12, "whip": 10, "zoom_in": 8, "slide": 6, "wipe": 6, "iris": 4,
                          "spin": 5, "film_burn": 5, "light_leak": 4, "luma_fade": 4}, "big": "whip"},
}


def _captions_minimal():
    s = CaptionStyle(font="dodum", size=0.046, shadow=0.8, y=0.87, max_words=9, max_chars=22, max_lines=2,
                     animation="rise", letter_spacing=0.02)
    return s, copy.deepcopy(s)


def _captions_handwriting():
    s = CaptionStyle(font="pen", size=0.088, stroke=0.045, stroke_color=(30, 30, 30), shadow=0.85, y=0.80,
                     max_words=6, max_chars=16, max_lines=2, animation="slide", rotate=-2.0)
    sp = CaptionStyle(font="gothic", size=0.050, box=(0, 0, 0, 150), shadow=0.0, y=0.87, max_words=8, max_chars=20,
                      max_lines=2, animation="fade")
    return s, sp


def _captions_variety():
    s = CaptionStyle(font="blackhan", size=0.078, fill=(255, 255, 255), highlight=(255, 214, 0), stroke=0.15,
                     stroke_color=(25, 25, 25), shadow=0.6, y=0.76, max_words=4, max_chars=12, max_lines=2,
                     animation="pop")
    sp = CaptionStyle(font="blackhan", size=0.068, fill=(255, 255, 255), highlight=(255, 214, 0), stroke=0.15,
                      stroke_color=(25, 25, 25), shadow=0.6, y=0.8, max_words=4, max_chars=12, max_lines=2,
                      animation="pop")
    return s, sp


def _captions_box():
    s = CaptionStyle(font="gothic", size=0.048, box=(0, 0, 0, 165), shadow=0.0, y=0.86, max_words=8, max_chars=20,
                     max_lines=2, animation="fade")
    return s, copy.deepcopy(s)


def _captions_cinema():
    s = CaptionStyle(font="batang", size=0.040, shadow=0.75, y=0.935, max_words=10, max_chars=26, max_lines=1,
                     animation="fade", letter_spacing=0.04)
    sp = CaptionStyle(font="batang", size=0.042, shadow=0.8, y=0.9, max_words=9, max_chars=24, max_lines=2,
                      animation="fade", letter_spacing=0.02)
    return s, sp


def _captions_bubble():
    s = CaptionStyle(font="dohyeon", size=0.054, fill=(34, 34, 34), box=(255, 255, 255, 238), shadow=0.0, y=0.84,
                     max_words=6, max_chars=16, max_lines=2, animation="pop")
    sp = CaptionStyle(font="dohyeon", size=0.05, fill=(34, 34, 34), box=(255, 255, 255, 228), shadow=0.0, y=0.86,
                      max_words=7, max_chars=18, max_lines=2, animation="pop")
    return s, sp


def _captions_typewriter():
    s = CaptionStyle(font="gothic_r", size=0.05, shadow=0.85, y=0.86, max_words=8, max_chars=20, animation="typewriter")
    sp = CaptionStyle(font="gothic", size=0.048, shadow=0.85, stroke=0.05, y=0.88, max_words=8, max_chars=20,
                      animation="fade")
    return s, sp


def _captions_neon():
    s = CaptionStyle(font="gothic", size=0.058, fill=(255, 255, 255), shadow=0.0, y=0.84, max_words=6, max_chars=16,
                     animation="fade", glow=0.9, glow_color=(255, 70, 190))
    sp = CaptionStyle(font="gothic", size=0.05, fill=(255, 255, 255), shadow=0.0, y=0.87, max_words=8, max_chars=20,
                      animation="fade", glow=0.8, glow_color=(70, 190, 255))
    return s, sp


CAPTION_PRESETS = {
    "minimal": ("미니멀", "작고 깔끔한 흰 글씨 (감성 브이로그)", _captions_minimal),
    "handwriting": ("손글씨", "펜으로 쓴 듯한 귀여운 자막", _captions_handwriting),
    "variety": ("예능 자막", "굵은 테두리의 큰 글씨, 말하는 단어 강조", _captions_variety),
    "box": ("박스 자막", "검은 반투명 박스 위 흰 글씨 (가독성 최고)", _captions_box),
    "cinema": ("영화 자막", "명조체 한 줄 자막", _captions_cinema),
    "bubble": ("말풍선", "흰 말풍선 스티커 자막", _captions_bubble),
    "typewriter": ("타자기", "한 글자씩 타이핑", _captions_typewriter),
    "neon": ("네온", "빛나는 네온 글씨", _captions_neon),
}

LOOKS = {
    "natural": ("자연스럽게", "원본 느낌 그대로, 밝기·색만 맞춤",
                dict(saturation=1.05, contrast=0.07, warmth=0.0, tint=0.0, teal_orange=0.0, fade=0.0, exposure=0.0,
                     vignette=0.08, grain=0.0, halation=0.0, camcorder=0.0)),
    "warm": ("따뜻한 감성", "포근한 햇살 톤",
             dict(saturation=1.06, contrast=0.08, warmth=0.07, tint=0.005, teal_orange=0.0, fade=0.025, exposure=0.02,
                  vignette=0.15, grain=0.08, halation=0.08, camcorder=0.0)),
    "film": ("필름 (포트라)", "따뜻한 필름 색감과 입자, 빛 번짐",
             dict(saturation=0.94, contrast=0.07, warmth=0.05, tint=0.01, teal_orange=0.0, fade=0.06, exposure=0.02,
                  vignette=0.2, grain=0.45, halation=0.35, camcorder=0.0)),
    "fuji": ("필름 (후지)", "초록빛 그림자와 차분한 색",
             dict(saturation=0.92, contrast=0.1, warmth=-0.015, tint=-0.035, teal_orange=0.15, fade=0.045,
                  exposure=0.0, vignette=0.18, grain=0.3, halation=0.15, camcorder=0.0)),
    "cool": ("청량한", "맑고 시원한 파란 톤",
             dict(saturation=1.12, contrast=0.09, warmth=-0.05, tint=0.0, teal_orange=0.0, fade=0.0, exposure=0.05,
                  vignette=0.08, grain=0.0, halation=0.0, camcorder=0.0)),
    "moody": ("무디 시네마", "어둡고 깊은 틸-오렌지",
              dict(saturation=0.95, contrast=0.17, warmth=0.0, tint=0.0, teal_orange=0.6, fade=0.03, exposure=-0.06,
                   vignette=0.3, grain=0.2, halation=0.1, camcorder=0.0)),
    "vintage": ("빈티지", "바랜 색과 굵은 입자",
                dict(saturation=0.78, contrast=0.05, warmth=0.09, tint=0.02, teal_orange=0.0, fade=0.1, exposure=0.0,
                     vignette=0.3, grain=0.55, halation=0.2, camcorder=0.0)),
    "mono": ("흑백", "진한 흑백 필름",
             dict(saturation=0.0, contrast=0.18, warmth=0.0, tint=0.0, teal_orange=0.0, fade=0.03, exposure=0.0,
                  vignette=0.25, grain=0.3, halation=0.0, camcorder=0.0)),
    "vivid": ("쨍하게", "선명하고 진한 색",
              dict(saturation=1.28, contrast=0.16, warmth=0.02, tint=0.0, teal_orange=0.0, fade=0.0, exposure=0.02,
                   vignette=0.12, grain=0.0, halation=0.0, camcorder=0.0)),
    "pastel": ("화사한 파스텔", "밝고 부드러운 파스텔 톤",
               dict(saturation=0.88, contrast=0.02, warmth=0.03, tint=0.025, teal_orange=0.0, fade=0.08, exposure=0.07,
                    vignette=0.05, grain=0.0, halation=0.1, camcorder=0.0)),
    "camcorder": ("캠코더 Y2K", "2000년대 캠코더 화질과 스캔라인",
                  dict(saturation=1.12, contrast=0.1, warmth=0.03, tint=0.0, teal_orange=0.0, fade=0.03, exposure=0.02,
                       vignette=0.22, grain=0.35, halation=0.1, camcorder=1.0)),
}

PACES = {"slow": ("느리게", 0.75), "normal": ("보통", 1.0), "fast": ("빠르게", 1.3)}


def caption_preset(name: str) -> tuple[CaptionStyle, CaptionStyle]:
    return CAPTION_PRESETS[name][2]()


# ---------------------------------------------------------------------------------------------
# presets

def _viral() -> Style:
    story, speech = _captions_variety()
    return Style(
        name="viral", label="예능·챌린지 (바이럴)",
        description="조회수 상위 엔터테인먼트형: 초반 훅, 1~2초 컷, 비트 싱크, 펀치 줌, 예능 자막, 효과음.",
        avg_shot=1.7, min_shot=0.7, max_shot=3.5, video_mult=1.5, energy_contrast=0.55,
        hook=True, punch_in=0.55, beat_bumps=True, kb_zoom=0.12, collage=0.3, montage=0.5,
        transitions={"cut": 52, "zoom_in": 14, "whip": 16, "flash": 9, "glitch": 5, "slide": 4},
        big_transition="flash", intro="impact", chapter_style="bold", chapter_transition="zoom_in",
        outro_style="subscribe", title_font="blackhan", subtitle_font="blackhan", accent=(255, 214, 0),
        captions=story, speech_captions=speech, story_captions="sparse",
        grade=GradeStyle(saturation=1.22, contrast=0.16, warmth=0.02, vignette=0.18),
        music_genre="edm", genres=("edm", "pop"), bpm=(124, 128), duck_db=-14.0, whoosh=0.8, impact=0.9,
        caption_preset="variety", look="vivid", transition_set="dynamic",
    )


def _vlog() -> Style:
    story, speech = _captions_handwriting()
    return Style(
        name="vlog", label="브이로그",
        description="인기 브이로그형: 자연스러운 2~3초 컷, 휩 팬·슬라이드 전환, 손글씨 자막, 챕터 카드, 경쾌한 팝.",
        avg_shot=2.4, min_shot=1.0, max_shot=5.0, video_mult=1.7, energy_contrast=0.4,
        hook=False, punch_in=0.25, beat_bumps=False, kb_zoom=0.10, collage=0.6, montage=0.3,
        transitions={"cut": 44, "whip": 20, "slide": 13, "crossfade": 15, "zoom_in": 8},
        big_transition="whip", intro="pop", chapter_style="card", chapter_transition="whip",
        title_font="blackhan", subtitle_font="gothic", accent=(255, 196, 64),
        captions=story, speech_captions=speech, story_captions="sparse",
        grade=GradeStyle(saturation=1.10, contrast=0.10, warmth=0.05, fade=0.02, vignette=0.14),
        music_genre="pop", genres=("pop", "acoustic", "lofi"), bpm=(108, 116), duck_db=-14.0, whoosh=0.55,
        impact=0.5, caption_preset="handwriting", look="warm", transition_set="dynamic",
    )


def _daily() -> Style:
    story, speech = _captions_minimal()
    return Style(
        name="daily", label="감성 일상 브이로그",
        description="'a day in my life' 감성: 미니멀 인트로, 느긋한 컷과 디졸브, 필름 색감, 작은 흰 자막, 로파이.",
        avg_shot=2.9, min_shot=1.3, max_shot=6.0, video_mult=1.6, energy_contrast=0.25,
        hook=False, punch_in=0.0, kb_zoom=0.07, slow_motion=True, collage=0.7, montage=0.15,
        transitions={"cut": 56, "crossfade": 26, "luma_fade": 9, "blur_dissolve": 9},
        transition_time={"crossfade": 0.9},
        big_transition="crossfade", intro="minimal", chapter_style="minimal", chapter_transition="dip_black",
        outro_style="thanks", title_font="batang", subtitle_font="dodum", accent=(245, 232, 210),
        captions=story, speech_captions=speech, story_captions="sparse", outro_cta=False,
        grade=GradeStyle(**LOOKS["film"][2]),
        music_genre="lofi", genres=("lofi", "acoustic", "piano"), bpm=(78, 88), duck_db=-12.0, whoosh=0.0,
        impact=0.2, caption_preset="minimal", look="film", transition_set="smooth",
    )


def _travel() -> Style:
    story, speech = _captions_minimal()
    return Style(
        name="travel", label="여행 브이로그",
        description="여행 브이로그형: 하이라이트 몽타주 인트로, DAY 챕터 카드, 비트 컷·휩 팬, 타임랩스, 선명한 색, 어쿠스틱.",
        avg_shot=2.1, min_shot=0.9, max_shot=5.0, video_mult=1.6, energy_contrast=0.45,
        hook=True, punch_in=0.2, kb_zoom=0.10, slow_motion=True, collage=0.6, montage=0.4, timelapse=True,
        transitions={"cut": 40, "whip": 16, "zoom_in": 10, "crossfade": 14, "slide": 8, "light_leak": 6,
                     "film_burn": 6},
        big_transition="whip", intro="montage", chapter_style="card", chapter_transition="whip",
        outro_style="subscribe", title_font="blackhan", subtitle_font="gothic_r", accent=(255, 205, 90),
        captions=story, speech_captions=speech, story_captions="sparse",
        grade=GradeStyle(saturation=1.14, contrast=0.12, warmth=0.03, vignette=0.14, halation=0.05),
        music_genre="acoustic", genres=("acoustic", "pop", "cinematic"), bpm=(98, 112), duck_db=-13.0,
        whoosh=0.6, impact=0.6, caption_preset="minimal", look="vivid", transition_set="dynamic",
    )


def _food() -> Style:
    story, speech = _captions_bubble()
    return Style(
        name="food", label="카페·맛집",
        description="카페·맛집 브이로그형: 음식 클로즈업 펀치 줌, 넘버링 챕터(1. 카페 2. 파스타), 말풍선 자막, 따뜻한 톤.",
        avg_shot=2.2, min_shot=1.0, max_shot=4.5, video_mult=1.6, energy_contrast=0.4,
        hook=True, punch_in=0.3, kb_zoom=0.12, slow_motion=True, collage=0.6, montage=0.3,
        transitions={"cut": 50, "whip": 12, "zoom_in": 12, "slide": 8, "crossfade": 18},
        big_transition="zoom_in", intro="pop", chapter_style="number", chapter_transition="whip",
        outro_style="subscribe", title_font="dohyeon", subtitle_font="gothic", accent=(255, 150, 90),
        captions=story, speech_captions=speech, story_captions="sparse",
        grade=GradeStyle(saturation=1.15, contrast=0.1, warmth=0.06, vignette=0.14, halation=0.06),
        music_genre="lofi", genres=("lofi", "acoustic", "pop"), bpm=(88, 100), duck_db=-13.0, whoosh=0.5,
        impact=0.45, caption_preset="bubble", look="warm", transition_set="dynamic",
    )


def _camcorder() -> Style:
    story, speech = _captions_typewriter()
    return Style(
        name="camcorder", label="캠코더 Y2K",
        description="요즘 유행하는 캠코더 감성: REC·날짜 스탬프, 살짝 흔들리는 화면, 스캔라인, 글리치 전환.",
        avg_shot=2.4, min_shot=1.0, max_shot=5.0, video_mult=1.6, energy_contrast=0.3,
        hook=False, punch_in=0.0, kb_zoom=0.04, handheld=1.0, collage=0.35, montage=0.2,
        transitions={"cut": 60, "crossfade": 10, "glitch": 8, "dip_white": 6, "rgb_split": 6, "flash": 10},
        big_transition="glitch", intro="camcorder", chapter_style="stamp", chapter_transition="glitch",
        outro_style="simple", date_stamp=True, title_font="gothic", subtitle_font="gothic", accent=(255, 64, 64),
        captions=story, speech_captions=speech, story_captions="sparse", outro_cta=False,
        grade=GradeStyle(**LOOKS["camcorder"][2]),
        music_genre="pop", genres=("pop", "lofi"), bpm=(100, 112), duck_db=-13.0, whoosh=0.3, impact=0.3,
        caption_preset="typewriter", look="camcorder", transition_set="glitch",
    )


def _routine() -> Style:
    story, speech = _captions_minimal()
    return Style(
        name="routine", label="루틴·갓생 브이로그",
        description="모닝 루틴·공부·운동 기록형: 매거진 인트로, 시각 스탬프 챕터, 깔끔한 컷과 타임랩스, 파스텔 톤.",
        avg_shot=2.4, min_shot=1.0, max_shot=5.0, video_mult=1.6, energy_contrast=0.3,
        hook=False, punch_in=0.1, kb_zoom=0.06, collage=0.6, montage=0.25, timelapse=True,
        transitions={"cut": 62, "crossfade": 16, "push_up": 6, "wipe": 8, "slide": 8},
        big_transition="wipe", intro="magazine", chapter_style="stamp", chapter_transition="wipe",
        outro_style="thanks", title_font="bebas", subtitle_font="dodum", accent=(120, 170, 255),
        captions=story, speech_captions=speech, story_captions="sparse", outro_cta=False,
        grade=GradeStyle(**LOOKS["pastel"][2]),
        music_genre="lofi", genres=("lofi", "piano"), bpm=(80, 90), duck_db=-12.0, whoosh=0.3, impact=0.3,
        caption_preset="minimal", look="pastel", transition_set="cut",
    )


def _cinematic() -> Style:
    story, speech = _captions_cinema()
    return Style(
        name="cinematic", label="시네마틱 필름",
        description="여행·시네마틱 필름형: 2.39:1 레터박스, 틸-오렌지 그레이딩, 느린 켄번스와 디졸브, 앰비언트 스코어.",
        avg_shot=3.4, min_shot=1.6, max_shot=7.0, video_mult=1.4, energy_contrast=0.35,
        hook=False, punch_in=0.0, beat_bumps=False, kb_zoom=0.09, slow_motion=True, collage=0.2, montage=0.1,
        transitions={"crossfade": 42, "cut": 34, "dip_black": 10, "light_leak": 8, "blur_dissolve": 6},
        transition_time={"crossfade": 1.0, "dip_black": 1.2},
        big_transition="dip_black", intro="cinematic", chapter_style="minimal", chapter_transition="dip_black",
        outro_style="simple", title_font="bebas", subtitle_font="batang", accent=(236, 200, 150),
        captions=story, speech_captions=speech, story_captions="sparse", outro_cta=False,
        grade=GradeStyle(saturation=1.02, contrast=0.16, warmth=0.0, teal_orange=0.55, fade=0.035, vignette=0.28,
                         grain=0.35, halation=0.12, letterbox=2.39),
        music_genre="cinematic", genres=("cinematic", "piano"), bpm=(82, 90), duck_db=-12.0, whoosh=0.35,
        impact=0.8, caption_preset="cinema", look="moody", transition_set="smooth",
    )


def _memories() -> Style:
    story = CaptionStyle(font="dohyeon", size=0.060, stroke=0.03, stroke_color=(40, 30, 25), shadow=0.8, y=0.84,
                         max_words=7, max_chars=18, animation="fade")
    speech = CaptionStyle(font="gothic", size=0.048, shadow=0.8, stroke=0.06, y=0.88, max_words=8, max_chars=20,
                          animation="fade")
    return Style(
        name="memories", label="추억·가족·웨딩",
        description="감성 추억 영상형: 부드러운 디졸브와 라이트릭, 따뜻하고 포근한 톤, 피아노·스트링 음악, 잔잔한 자막.",
        avg_shot=3.0, min_shot=1.5, max_shot=6.0, video_mult=1.5, energy_contrast=0.3,
        hook=False, punch_in=0.0, beat_bumps=False, kb_zoom=0.11, slow_motion=True, collage=0.5, montage=0.1,
        transitions={"crossfade": 50, "light_leak": 18, "cut": 18, "blur_dissolve": 8, "dip_white": 6},
        transition_time={"crossfade": 1.1, "light_leak": 1.2},
        big_transition="light_leak", intro="soft", chapter_style="minimal", chapter_transition="light_leak",
        outro_style="thanks", title_font="myeongjo", subtitle_font="dohyeon", accent=(255, 226, 190),
        captions=story, speech_captions=speech, story_captions="sparse", outro_cta=False,
        grade=GradeStyle(saturation=1.03, contrast=0.06, warmth=0.07, fade=0.04, vignette=0.2, grain=0.12,
                         halation=0.15),
        music_genre="piano", genres=("piano", "acoustic"), bpm=(70, 76), duck_db=-12.0, whoosh=0.0, impact=0.25,
        caption_preset="", look="warm", transition_set="smooth",
    )


def _shorts() -> Style:
    story, speech = _captions_variety()
    story.size, story.y, story.max_words, story.max_chars = 0.095, 0.66, 3, 10
    speech.size, speech.y = 0.085, 0.68
    return Style(
        name="shorts", label="쇼츠·릴스 (세로)",
        description="유튜브 쇼츠/릴스형 9:16: 첫 1초 훅, 1.3초 초고속 컷, 화면 중앙 대형 자막, 60초 이내.",
        avg_shot=1.35, min_shot=0.6, max_shot=3.0, video_mult=1.6, energy_contrast=0.5,
        hook=True, punch_in=0.5, beat_bumps=True, kb_zoom=0.13, collage=0.2, montage=0.5,
        transitions={"cut": 56, "zoom_in": 16, "whip": 14, "flash": 8, "glitch": 6},
        big_transition="zoom_in", intro="shorts", chapter_style="lowerthird", chapter_transition="zoom_in",
        outro_style="subscribe", title_font="blackhan", subtitle_font="blackhan", accent=(255, 214, 0),
        captions=story, speech_captions=speech, story_captions="sparse",
        grade=GradeStyle(saturation=1.2, contrast=0.15, warmth=0.02, vignette=0.12),
        music_genre="edm", genres=("edm", "pop"), bpm=(126, 130), duck_db=-14.0, whoosh=0.75, impact=0.85,
        default_aspect="9:16", max_duration=59.0, caption_preset="variety", look="vivid", transition_set="dynamic",
    )


def _lofi() -> Style:
    story = CaptionStyle(font="pen", size=0.082, stroke=0.04, stroke_color=(30, 30, 30), shadow=0.8, y=0.82,
                         max_words=6, max_chars=16, animation="typewriter")
    speech = CaptionStyle(font="gothic", size=0.048, box=(0, 0, 0, 140), shadow=0.0, y=0.87, max_words=8,
                          max_chars=20, animation="fade")
    return Style(
        name="lofi", label="감성 데일리 (로파이)",
        description="감성 일상 기록형: 빈티지 색감과 그레인, 여유로운 컷, 손글씨 자막, 로파이 비트.",
        avg_shot=2.8, min_shot=1.3, max_shot=6.0, video_mult=1.5, energy_contrast=0.3,
        hook=False, punch_in=0.0, beat_bumps=False, kb_zoom=0.08, collage=0.6, montage=0.15,
        transitions={"cut": 42, "crossfade": 36, "slide": 10, "dip_black": 6, "blur_dissolve": 6},
        big_transition="crossfade", intro="typewriter", chapter_style="minimal", chapter_transition="dip_black",
        outro_style="simple", title_font="pen", subtitle_font="gothic", accent=(250, 232, 200),
        captions=story, speech_captions=speech, story_captions="sparse", outro_cta=False,
        grade=GradeStyle(saturation=0.9, contrast=0.05, warmth=0.06, tint=0.02, fade=0.07, vignette=0.24,
                         grain=0.5, halation=0.1),
        music_genre="lofi", genres=("lofi",), bpm=(80, 86), duck_db=-12.0, whoosh=0.0, impact=0.0,
        caption_preset="", look="vintage", transition_set="smooth",
    )


_FACTORIES = {"vlog": _vlog, "daily": _daily, "travel": _travel, "food": _food, "routine": _routine,
              "camcorder": _camcorder, "viral": _viral, "cinematic": _cinematic, "memories": _memories,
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


# ---------------------------------------------------------------------------------------------
# per-video customisation

def _is_set(v) -> bool:
    return v not in (None, "", "auto")


def customize(style: Style, s) -> Style:
    """Apply the user's individual choices (Settings) on top of a preset. Returns a new Style."""
    st = copy.deepcopy(style)
    if _is_set(getattr(s, "intro_style", None)) and s.intro_style != "none" and s.intro_style in INTRO_STYLES:
        st.intro = s.intro_style
    if _is_set(getattr(s, "caption_style", None)) and s.caption_style in CAPTION_PRESETS:
        st.captions, st.speech_captions = caption_preset(s.caption_style)
        st.caption_preset = s.caption_style
        if st.default_aspect == "9:16":
            st.captions.y = min(st.captions.y, 0.74)
    size = float(getattr(s, "caption_size", 1.0) or 1.0)
    if abs(size - 1.0) > 1e-3:
        size = min(1.6, max(0.6, size))
        for cs in (st.captions, st.speech_captions):
            if cs is not None:
                cs.size *= size
                cs.max_chars = max(6, int(round(cs.max_chars / size)))
    if _is_set(getattr(s, "look", None)) and s.look in LOOKS:
        letterbox = st.grade.letterbox
        for k, v in LOOKS[s.look][2].items():
            setattr(st.grade, k, v)
        st.grade.letterbox = letterbox
        st.look = s.look
        if s.look == "camcorder":
            st.date_stamp = True
            st.handheld = max(st.handheld, 0.6)
    if _is_set(getattr(s, "transition_style", None)) and s.transition_style in TRANSITION_SETS:
        ts = TRANSITION_SETS[s.transition_style]
        st.transitions = dict(ts["weights"])
        st.big_transition = ts["big"]
        st.transition_set = s.transition_style
    if _is_set(getattr(s, "chapter_style", None)) and s.chapter_style in CHAPTER_STYLES:
        st.chapter_style = s.chapter_style
    if _is_set(getattr(s, "outro_style", None)) and s.outro_style in OUTRO_STYLES:
        st.outro_style = s.outro_style
        st.outro_cta = s.outro_style == "subscribe"
    pace = float(getattr(s, "pace", 1.0) or 1.0)
    if abs(pace - 1.0) > 1e-3:
        pace = min(1.6, max(0.6, pace))
        st.avg_shot /= pace
        st.max_shot /= pace
        st.min_shot = max(0.5, st.min_shot / pace ** 0.7)
        st.energy_contrast = min(0.6, st.energy_contrast * (1 + (pace - 1) * 0.5))
        if pace > 1.1:
            st.punch_in = max(st.punch_in, 0.2)
            st.montage = max(st.montage, 0.4)
    # effect toggles (None = style default)
    lb = getattr(s, "letterbox", None)
    if lb is not None:
        st.grade.letterbox = 2.39 if lb else 0.0
    gr = getattr(s, "grain", None)
    if gr is not None:
        st.grade.grain = max(st.grade.grain, 0.35) if gr else 0.0
    for attr in ("date_stamp", "timelapse", "slow_motion"):
        v = getattr(s, attr, None)
        if v is not None:
            setattr(st, attr, bool(v))
    v = getattr(s, "collage", None)
    if v is not None:
        st.collage = 0.8 if v else 0.0
    return st


def options_catalog() -> dict:
    """Everything the UI needs to render the option controls."""
    def reg(d):
        return [{"value": k, "label": v[0], "description": v[1]} for k, v in d.items()]

    return {
        "styles": [{"value": s.name, "label": s.label, "description": s.description, "aspect": s.default_aspect,
                    "genre": s.music_genre, "intro": s.intro, "chapter_style": s.chapter_style,
                    "caption_style": s.caption_preset, "look": s.look, "transition_style": s.transition_set}
                   for s in list_styles()],
        "intro_styles": reg(INTRO_STYLES),
        "chapter_styles": reg(CHAPTER_STYLES),
        "chapter_modes": reg(CHAPTER_MODES),
        "outro_styles": reg(OUTRO_STYLES),
        "transition_styles": [{"value": k, "label": v["label"], "description": v["description"]}
                              for k, v in TRANSITION_SETS.items()],
        "caption_styles": [{"value": k, "label": v[0], "description": v[1]} for k, v in CAPTION_PRESETS.items()],
        "looks": [{"value": k, "label": v[0], "description": v[1]} for k, v in LOOKS.items()],
        "paces": [{"value": k, "label": v[0], "factor": v[1]} for k, v in PACES.items()],
        "max_duration": MAX_DURATION,
    }
