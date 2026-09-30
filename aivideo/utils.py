"""Shared helpers: easing curves, paths, logging, small math utilities."""
from __future__ import annotations

import functools
import hashlib
import logging
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent
ASSETS_DIR = Path(os.environ.get("AIVIDEO_ASSETS", ROOT_DIR / "assets"))
CACHE_DIR = Path(os.environ.get("AIVIDEO_CACHE", Path.home() / ".cache" / "aivideo"))

log = logging.getLogger("aivideo")


def setup_logging(verbose: bool = False, quiet: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO
    if log.handlers:
        log.setLevel(level)
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    log.addHandler(handler)
    log.setLevel(level)
    log.propagate = False


@functools.lru_cache(maxsize=4096)
def _fingerprint(path: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as fh:
        h.update(fh.read(65536))
        if size > 131072:
            fh.seek(size - 65536)
            h.update(fh.read(65536))
    return h.hexdigest()


def file_fingerprint(path: str | os.PathLike) -> str:
    """Identity of a file's content (size + first/last 64 KB), independent of where it lives.

    Analysis and speech caches use it, so the same photos/videos are never analysed twice, whether
    they are read in place, uploaded again, or copied to another folder."""
    st = os.stat(path)
    return _fingerprint(os.fspath(path), st.st_size, st.st_mtime_ns)


def available_memory_gb() -> float | None:
    """Free physical memory right now (GB), or None when unknown."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _Mem(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = _Mem()
            st.dwLength = ctypes.sizeof(_Mem)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return st.ullAvailPhys / 1024 ** 3
            return None
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 1024 ** 2
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3 * 0.5   # macOS: half of RAM
    except Exception:
        return None


def quiet_opencv() -> None:
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    try:
        import cv2

        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:  # pragma: no cover - depends on OpenCV build
        pass


# --------------------------------------------------------------------------- easing

def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def lerp(a, b, t):
    return a + (b - a) * t


def ease_linear(t):
    return clamp(t)


def ease_in_out_sine(t):
    t = clamp(t)
    return -(math.cos(math.pi * t) - 1.0) / 2.0


def ease_out_cubic(t):
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_cubic(t):
    t = clamp(t)
    return t ** 3


def ease_in_out_cubic(t):
    t = clamp(t)
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def ease_out_expo(t):
    t = clamp(t)
    return 1.0 if t >= 1.0 else 1.0 - 2 ** (-10 * t)


def ease_in_expo(t):
    t = clamp(t)
    return 0.0 if t <= 0.0 else 2 ** (10 * t - 10)


def ease_out_back(t, overshoot=1.70158):
    t = clamp(t)
    c3 = overshoot + 1
    return 1 + c3 * (t - 1) ** 3 + overshoot * (t - 1) ** 2


def ease_in_out_quint(t):
    t = clamp(t)
    return 16 * t ** 5 if t < 0.5 else 1 - (-2 * t + 2) ** 5 / 2


def smooth_motion(t):
    """Mostly linear drift with softened ends - Ken Burns moves that never 'stop' at a cut."""
    t = clamp(t)
    return 0.65 * t + 0.35 * ease_in_out_sine(t)


EASINGS = {
    "linear": ease_linear,
    "sine": ease_in_out_sine,
    "out_cubic": ease_out_cubic,
    "in_cubic": ease_in_cubic,
    "in_out_cubic": ease_in_out_cubic,
    "out_expo": ease_out_expo,
    "in_expo": ease_in_expo,
    "out_back": ease_out_back,
    "in_out_quint": ease_in_out_quint,
    "smooth": smooth_motion,
}


# --------------------------------------------------------------------------- text helpers

_EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "\U00002B00-\U00002BFF"
    "\U0000FE0F\U0000200D"
    "]+",
    flags=re.UNICODE,
)


def strip_emoji(text: str) -> str:
    return re.sub(r"\s{2,}", " ", _EMOJI_RE.sub("", text or "")).strip()


def fmt_timestamp(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def has_hangul(text: str) -> bool:
    return any("가" <= ch <= "힣" or "ㄱ" <= ch <= "ㆎ" for ch in text or "")


def safe_stem(path: str | Path) -> str:
    stem = Path(path).stem
    return re.sub(r"[^\w\-가-힣]+", "_", stem).strip("_") or "video"


def rng_for(seed: int | None, *salt) -> np.random.Generator:
    # Python's hash() of str is salted per process, so mix the salt by hand to stay reproducible.
    mix = 0 if seed is None else int(seed) & 0xFFFFFFFF
    for s in salt:
        for ch in str(s):
            mix = (mix * 131 + ord(ch)) & 0xFFFFFFFF
    return np.random.default_rng(mix)


def weighted_choice(rng: np.random.Generator, weights: dict, exclude=()):
    items = [(k, w) for k, w in weights.items() if w > 0 and k not in exclude]
    if not items:
        items = [(k, w) for k, w in weights.items() if w > 0]
    keys = [k for k, _ in items]
    w = np.array([w for _, w in items], dtype=float)
    return keys[int(rng.choice(len(keys), p=w / w.sum()))]
