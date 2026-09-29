"""Media discovery and loading (photos incl. iPhone HEIC, videos, music)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import ffmpeg
from .utils import log

try:  # iPhone photos
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF = True
except Exception:  # pragma: no cover - optional dependency
    HEIF = False

Image.MAX_IMAGE_PIXELS = 400_000_000
_ONE_SECOND = timedelta(seconds=1)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif", ".avif", ".gif"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts", ".m2ts", ".3gp", ".wmv", ".flv",
             ".mpg", ".mpeg", ".ts"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}


@dataclass
class MediaItem:
    id: int
    path: str
    kind: str                      # "image" | "video"
    width: int = 0
    height: int = 0
    duration: float = 0.0
    fps: float = 30.0
    has_audio: bool = False
    timestamp: datetime | None = None
    ts_source: str = ""                # exif | meta | name | mtime | neighbor  (mtime is a weak guess)
    # --- analysis (filled by analysis.py)
    score: float = 0.5
    sharpness: float = 0.0
    brightness: float = 0.5
    colorfulness: float = 0.0
    faces: list = field(default_factory=list)          # normalised (x, y, w, h)
    focus: tuple = (0.5, 0.45)                         # normalised point of interest
    subject: tuple = (0.25, 0.2, 0.75, 0.8)            # normalised box that should stay in frame
    tags: list = field(default_factory=list)
    dhash: int = 0
    mean_rgb: tuple = (0.45, 0.45, 0.45)
    luma_median: float = 0.45
    motion: float = 0.0
    # video only
    sample_times: list = field(default_factory=list)
    sample_scores: list = field(default_factory=list)
    scene_cuts: list = field(default_factory=list)
    sample_hashes: list = field(default_factory=list)
    best_time: float = 0.0
    speech: list = field(default_factory=list)         # [{"start","end","text","words":[{"start","end","word"}]}]
    speech_ratio: float = 0.0
    # --- AI
    caption: str | None = None
    _thumb: np.ndarray | None = field(default=None, repr=False)

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else 1.0

    @property
    def name(self) -> str:
        return Path(self.path).name

    def thumb(self, max_side: int = 384) -> np.ndarray:
        if self._thumb is None or max(self._thumb.shape[:2]) < max_side * 0.9:
            if self.kind == "image":
                self._thumb = load_image(self.path, max_side=max_side)
            else:
                fr = ffmpeg.grab_frame(self.path, self.best_time, max_side=max_side)
                self._thumb = fr if fr is not None else np.zeros((max_side * 9 // 16, max_side, 3), np.uint8)
        th = self._thumb
        s = max_side / max(th.shape[:2])
        if s < 0.999:
            import cv2

            th = cv2.resize(th, (max(1, int(th.shape[1] * s)), max(1, int(th.shape[0] * s))),
                            interpolation=cv2.INTER_AREA)
        return th


_NAME_TS = re.compile(r"(20\d{2}|19\d{2})[-_.]?(\d{2})[-_.]?(\d{2})[ _\-T]?(\d{2})[-_.:]?(\d{2})[-_.:]?(\d{2})")


def _timestamp_from_name(name: str) -> datetime | None:
    m = _NAME_TS.search(name)
    if not m:
        return None
    try:
        return datetime(*[int(g) for g in m.groups()])
    except ValueError:
        return None


def _exif_timestamp(img: Image.Image) -> datetime | None:
    try:
        exif = img.getexif()
        val = None
        try:
            val = exif.get_ifd(0x8769).get(36867) or exif.get_ifd(0x8769).get(36868)
        except Exception:
            pass
        val = val or exif.get(306)
        if val:
            return datetime.strptime(str(val).strip()[:19], "%Y:%m:%d %H:%M:%S")
    except Exception:
        return None
    return None


def load_image(path: str, max_side: int | None = None, min_side: int | None = None) -> np.ndarray:
    """Load an image as RGB uint8, honouring EXIF orientation. ``max_side`` enables fast JPEG draft decoding."""
    with Image.open(path) as img:
        if max_side and img.format == "JPEG":
            img.draft("RGB", (max_side, max_side))
        elif min_side and img.format == "JPEG":
            w, h = img.size
            s = min_side / min(w, h)
            if s < 1:
                img.draft("RGB", (int(w * s) + 1, int(h * s) + 1))
        img = ImageOps.exif_transpose(img)
        if getattr(img, "is_animated", False):
            img.seek(0)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
            bg.alpha_composite(img)
            img = bg
        img = img.convert("RGB")
        if max_side and max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.LANCZOS)
        return np.asarray(img).copy()


def _natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]


def scan_inputs(inputs: list[str]) -> tuple[list[Path], list[Path]]:
    """Expand files/folders into (visual media, audio files)."""
    visual, audio = [], []
    seen = set()
    for raw in inputs:
        p = Path(raw).expanduser()
        candidates = sorted((q for q in p.rglob("*") if q.is_file()), key=_natural_key) if p.is_dir() else [p]
        for q in candidates:
            if q.name.startswith(".") or not q.exists():
                continue
            key = str(q.resolve())
            if key in seen:
                continue
            seen.add(key)
            ext = q.suffix.lower()
            if ext in IMAGE_EXT or ext in VIDEO_EXT:
                visual.append(q)
            elif ext in AUDIO_EXT:
                audio.append(q)
    return visual, audio


def ingest(paths: list[Path]) -> list[MediaItem]:
    items: list[MediaItem] = []
    for path in paths:
        ext = path.suffix.lower()
        try:
            if ext in IMAGE_EXT:
                with Image.open(path) as img:
                    ts = _exif_timestamp(img)
                    w, h = img.size
                    try:
                        orient = img.getexif().get(0x0112, 1)
                    except Exception:
                        orient = 1
                    if orient in (5, 6, 7, 8):
                        w, h = h, w
                item = MediaItem(id=len(items), path=str(path), kind="image", width=w, height=h)
                item.timestamp = ts or _timestamp_from_name(path.name)
                item.ts_source = "exif" if ts else ("name" if item.timestamp else "")
            else:
                info = ffmpeg.probe(str(path))
                if not info.has_video or info.width <= 0 or info.duration <= 0.2:
                    log.warning("건너뜀 (영상 스트림 없음): %s", path.name)
                    continue
                item = MediaItem(id=len(items), path=str(path), kind="video", width=info.width, height=info.height,
                                 duration=info.duration, fps=info.fps, has_audio=info.has_audio)
                named = _timestamp_from_name(path.name)
                item.timestamp = info.creation_time or named
                item.ts_source = "meta" if info.creation_time else ("name" if named else "")
            if item.timestamp is None:
                item.timestamp = datetime.fromtimestamp(os.path.getmtime(path))
                item.ts_source = "mtime"
            items.append(item)
        except Exception as exc:
            log.warning("건너뜀 (읽을 수 없음) %s: %s", path.name, exc)
    _place_undated(items)
    return items


def strong_time(item: MediaItem) -> bool:
    return item.timestamp is not None and item.ts_source not in ("mtime", "")


def _place_undated(items: list[MediaItem]) -> None:
    """Files without a capture date (messenger downloads, edited exports) get the time of their
    filename neighbour (IMG_0012.MOV sits right after IMG_0011.JPG), instead of today's file date."""
    dated = [i for i in items if strong_time(i)]
    if not dated or len(dated) == len(items):
        return
    order = sorted(items, key=lambda i: _natural_key(Path(i.path)))   # same folder first, then file name
    last = None
    pending = []
    for it in order:
        if strong_time(it):
            last = it
            for k, p in enumerate(pending):          # undated files before the first dated one
                p.timestamp = it.timestamp - (len(pending) - k) * _ONE_SECOND
                p.ts_source = "neighbor"
            pending = []
        elif last is not None:
            it.timestamp = last.timestamp + _ONE_SECOND
            it.ts_source = "neighbor"
            last = it
        else:
            pending.append(it)
