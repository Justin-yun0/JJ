"""Thin, dependency-free wrapper around the ffmpeg binary.

ffmpeg is located in this order: $AIVIDEO_FFMPEG, the system PATH, then the static build that
ships inside the ``imageio-ffmpeg`` wheel - so users never have to install ffmpeg by hand.
"""
from __future__ import annotations

import functools
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .utils import log

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class FFmpegError(RuntimeError):
    pass


HDR_TRANSFERS = ("arib-std-b67", "smpte2084")
# HDR (BT.2020 HLG/PQ) -> SDR BT.709 with a filmic tone curve
TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
           "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


@functools.lru_cache(maxsize=4)
def _listing(kind: str) -> str:
    try:
        return run([kind], check=False).stdout.decode("utf-8", "replace")
    except Exception:
        return ""


def has_filter(name: str) -> bool:
    return re.search(rf"\s{re.escape(name)}\s", _listing("-filters")) is not None


def has_encoder(name: str) -> bool:
    return re.search(rf"\s{re.escape(name)}\s", _listing("-encoders")) is not None


@functools.lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    env = os.environ.get("AIVIDEO_FFMPEG")
    if env and Path(env).exists():
        return env
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - only when nothing is installed
        raise FFmpegError(
            "ffmpeg를 찾을 수 없습니다. `pip install imageio-ffmpeg` 로 설치하거나 ffmpeg를 PATH에 추가하세요."
        ) from exc


@functools.lru_cache(maxsize=1)
def ffprobe_exe() -> str | None:
    found = shutil.which("ffprobe")
    if found:
        return found
    sibling = Path(ffmpeg_exe()).with_name("ffprobe" + (".exe" if os.name == "nt" else ""))
    return str(sibling) if sibling.exists() else None


def run(args: list[str], *, input_bytes: bytes | None = None, capture: bool = True, check: bool = True):
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin", *args] if input_bytes is None else [ffmpeg_exe(), "-hide_banner", *args]
    log.debug("ffmpeg %s", " ".join(args))
    proc = subprocess.run(
        cmd,
        input=input_bytes,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE,
        creationflags=_NO_WINDOW,
    )
    if check and proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-2000:]
        raise FFmpegError(f"ffmpeg 실패 (code {proc.returncode}): {tail}")
    return proc


# --------------------------------------------------------------------------- probing

@dataclass
class ProbeInfo:
    duration: float = 0.0
    width: int = 0          # display width (rotation already applied)
    height: int = 0
    fps: float = 30.0
    rotation: int = 0
    has_video: bool = False
    has_audio: bool = False
    creation_time: datetime | None = None
    video_codec: str = ""
    hdr: bool = False            # HLG / PQ (e.g. iPhone HDR video) -> tone-mapped to SDR when decoding


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    value = value.strip().replace("Z", "+00:00")
    for fmt in (None, "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.fromisoformat(value) if fmt is None else datetime.strptime(value, fmt)
            return dt.replace(tzinfo=None) if dt.tzinfo is None else dt.astimezone().replace(tzinfo=None)
        except ValueError:
            continue
    return None


def _probe_ffprobe(path: str) -> ProbeInfo | None:
    exe = ffprobe_exe()
    if not exe:
        return None
    proc = subprocess.run(
        [exe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW,
    )
    if proc.returncode != 0:
        return None
    data = json.loads(proc.stdout.decode("utf-8", "replace") or "{}")
    info = ProbeInfo()
    fmt = data.get("format", {})
    info.duration = float(fmt.get("duration") or 0.0)
    info.creation_time = _parse_time((fmt.get("tags") or {}).get("creation_time"))
    for st in data.get("streams", []):
        if st.get("codec_type") == "video" and not info.has_video:
            if (st.get("disposition") or {}).get("attached_pic"):
                continue
            info.has_video = True
            info.video_codec = st.get("codec_name", "")
            info.hdr = st.get("color_transfer") in HDR_TRANSFERS
            w, h = int(st.get("width") or 0), int(st.get("height") or 0)
            rot = 0
            tags = st.get("tags") or {}
            if "rotate" in tags:
                rot = int(float(tags["rotate"]))
            for sd in st.get("side_data_list") or []:
                if "rotation" in sd:
                    rot = int(float(sd["rotation"]))
            info.rotation = rot % 360
            if info.rotation in (90, 270):
                w, h = h, w
            info.width, info.height = w, h
            rate = st.get("avg_frame_rate") or st.get("r_frame_rate") or "30/1"
            try:
                num, den = rate.split("/")
                info.fps = float(num) / float(den) if float(den) else 30.0
            except (ValueError, ZeroDivisionError):
                info.fps = 30.0
            if not info.duration:
                info.duration = float(st.get("duration") or 0.0)
        elif st.get("codec_type") == "audio":
            info.has_audio = True
    return info


_DUR_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_RES_RE = re.compile(r",\s*(\d{2,5})x(\d{2,5})")
_FPS_RE = re.compile(r"([\d.]+)(k?)\s+fps")
_TBR_RE = re.compile(r"([\d.]+)(k?)\s+tbr")
_ROT_RE = re.compile(r"rotation of\s*(-?[\d.]+)\s*degrees")
_ROT_TAG_RE = re.compile(r"^\s*rotate\s*:\s*(-?\d+)", re.M)
_CTIME_RE = re.compile(r"creation_time\s*:\s*(\S+(?:\s\d\d:\d\d:\d\d)?)")


def _probe_ffmpeg(path: str) -> ProbeInfo:
    proc = run(["-i", path], check=False)
    text = proc.stderr.decode("utf-8", "replace")
    info = ProbeInfo()
    m = _DUR_RE.search(text)
    if m:
        info.duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    m = _CTIME_RE.search(text)
    if m:
        info.creation_time = _parse_time(m.group(1))
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "Stream #" in line and "Video:" in line and "attached pic" not in line and not info.has_video:
            info.has_video = True
            info.video_codec = line.split("Video:")[1].strip().split(" ")[0].strip(",")
            info.hdr = any(t in line for t in HDR_TRANSFERS)
            r = _RES_RE.search(line)
            if r:
                info.width, info.height = int(r.group(1)), int(r.group(2))
            f = _FPS_RE.search(line) or _TBR_RE.search(line)
            if f:
                info.fps = float(f.group(1)) * (1000 if f.group(2) else 1)
            # rotation info lives in the following indented metadata/side-data lines
            block = []
            for nxt in lines[i + 1:]:
                if "Stream #" in nxt:
                    break
                block.append(nxt)
            block_text = "\n".join(block)
            rm = _ROT_RE.search(block_text)
            rot = 0
            if rm:
                rot = int(round(-float(rm.group(1))))
            else:
                rt = _ROT_TAG_RE.search(block_text)
                if rt:
                    rot = int(rt.group(1))
            info.rotation = rot % 360
            if info.rotation in (90, 270):
                info.width, info.height = info.height, info.width
        elif "Stream #" in line and "Audio:" in line:
            info.has_audio = True
    if not (1.0 <= info.fps <= 240.0):
        info.fps = 30.0
    return info


@functools.lru_cache(maxsize=512)
def probe(path: str) -> ProbeInfo:
    path = str(path)
    info = None
    try:
        info = _probe_ffprobe(path)
    except Exception:  # pragma: no cover - ffprobe edge cases
        info = None
    return info or _probe_ffmpeg(path)


# --------------------------------------------------------------------------- GPU decoding

# Phones film 4K HEVC (often HDR): decoding it is most of a render's work. When this PC's graphics chip
# can decode a codec (checked once per codec against the normal CPU decode), render readers use it.
_HW_ENV = "AIVIDEO_HWDEC"          # codec keys proven on this PC; inherited by the render worker processes
_HW_CODECS = {"hevc", "h264", "vp9", "av1"}
_HW_TESTED: dict[str, bool] = {}
_HW_BROKEN = False                 # a GPU decode failed mid-render: CPU for the rest of this process
HWACCEL_ARGS = ["-hwaccel", "auto"]
# threads per decoder in render workers (0 = ffmpeg decides = every core). Several workers each decoding
# 4K with one thread per core multiplied threads and memory (a 4K HEVC decoder keeps a frame per thread),
# which on a PC with many cores and 8-16 GB RAM ended in swapping and ~1 fps renders.
DECODE_THREADS = 0


def _hw_key(info: ProbeInfo) -> str:
    return f"v2:{info.video_codec}:{'hdr' if info.hdr else 'sdr'}"


def _hw_candidate(info: ProbeInfo) -> bool:
    return info.video_codec in _HW_CODECS and info.width * info.height >= 1700_000


def hw_decode_enabled(info: ProbeInfo) -> bool:
    if _HW_BROKEN or not _hw_candidate(info):
        return False
    return _hw_key(info) in os.environ.get(_HW_ENV, "").split(",")


def _hw_selftest(path: str, info: ProbeInfo) -> bool:
    """Decode a few frames on the GPU and on the CPU; the GPU is used only if it really ran and matches."""
    t = f"{min(1.0, info.duration / 3):.3f}"
    s = 320 / max(info.width, info.height)
    w, h = max(2, int(info.width * s) // 2 * 2), max(2, int(info.height * s) // 2 * 2)
    vf = f"scale={w}:{h}" + (f",{TONEMAP}" if info.hdr and hdr_tonemap_available() else "")

    def grab(hw: bool):
        args = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-v", "verbose" if hw else "error", *(HWACCEL_ARGS if hw else []),
                "-ss", t, "-i", str(path), "-frames:v", "4", "-an", "-sn", "-vf", vf,
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45,
                              creationflags=_NO_WINDOW)

    try:
        hw = grab(True)
        err = hw.stderr.decode("utf-8", "replace")
        if hw.returncode != 0 or "hwaccel type" not in err or "Failed setup" in err or not hw.stdout:
            return False
        sw = grab(False)
        n = min(len(hw.stdout), len(sw.stdout)) // (w * h * 3) * (w * h * 3)
        if n == 0:
            return False
        a = np.frombuffer(hw.stdout[:n], np.uint8).astype(np.int16)
        b = np.frombuffer(sw.stdout[:n], np.uint8).astype(np.int16)
        diff = float(np.abs(a - b).mean())
        log.debug("GPU decode test %s: diff %.2f", _hw_key(info), diff)
        if diff >= 4.0:
            return False
        # it must also be faster: copying 4K frames back from some graphics chips (DXVA2 on integrated
        # GPUs) is slower than decoding on the CPU. Timed like a render worker decodes (bounded threads).
        span = f"{min(3.0, max(1.0, info.duration - float(t) - 0.2)):.2f}"
        vf2 = f"scale=1920:-2" + (f",{TONEMAP}" if info.hdr and hdr_tonemap_available() else "")

        def timed(hw_on: bool) -> float:
            args = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-v", "error", *(HWACCEL_ARGS if hw_on else []),
                    "-threads", str(render_decode_threads()), "-ss", t, "-t", span, "-i", str(path), "-an", "-sn",
                    "-vf", vf2, "-c:v", "rawvideo", "-pix_fmt", "rgba", "-f", "null", "-"]
            t0 = time.time()
            r = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120,
                               creationflags=_NO_WINDOW)
            return time.time() - t0 if r.returncode == 0 else 1e9

        cpu_s, gpu_s = timed(False), timed(True)
        log.debug("GPU decode speed %s: gpu %.2fs cpu %.2fs", _hw_key(info), gpu_s, cpu_s)
        return bool(gpu_s <= cpu_s * 0.9)
    except Exception as exc:  # timeouts, missing drivers ... -> CPU decoding
        log.debug("GPU decode test failed: %s", exc)
        return False


def _hw_memory_path() -> Path:
    from .utils import CACHE_DIR

    return CACHE_DIR / "gpu_decode.json"


def _hw_memory() -> dict:
    try:
        return json.loads(_hw_memory_path().read_text(encoding="utf-8"))
    except Exception:
        return {}


def _hw_remember(key: str, ok: bool) -> None:
    """Test results are kept for two weeks (per ffmpeg build), so the check costs nothing on later videos."""
    try:
        mem = _hw_memory()
        mem[f"{ffmpeg_exe()}|{key}"] = [bool(ok), time.time()]
        path = _hw_memory_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"gpu_decode.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(mem), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def render_decode_threads() -> int:
    cpu = os.cpu_count() or 2
    workers = max(1, min(6, cpu - 1)) if cpu >= 3 else 1
    return max(2, min(4, cpu // workers))


def prepare_hw_decode(paths) -> list[str]:
    """Test GPU decoding once per codec used by the edit; the result is shared with render workers
    through the environment. AIVIDEO_HWACCEL=off forces CPU decoding."""
    if os.environ.get("AIVIDEO_HWACCEL", "auto").strip().lower() in ("0", "off", "no", "false", "cpu"):
        os.environ[_HW_ENV] = ""
        return []
    mem = _hw_memory()
    for p in paths:
        try:
            info = probe(str(p))
        except Exception:
            continue
        key = _hw_key(info)
        if not _hw_candidate(info):
            continue
        known = mem.get(f"{ffmpeg_exe()}|{key}")
        if known and time.time() - float(known[1]) < 14 * 86400:
            _HW_TESTED[key] = bool(known[0])          # includes "failed during a render" from a worker process
        elif key not in _HW_TESTED:
            _HW_TESTED[key] = _hw_selftest(str(p), info)
            _hw_remember(key, _HW_TESTED[key])
    enabled = sorted(k for k, v in _HW_TESTED.items() if v)
    os.environ[_HW_ENV] = ",".join(enabled)
    if enabled:
        log.info("GPU 영상 디코딩 사용: %s", ", ".join(enabled))
    return enabled


# --------------------------------------------------------------------------- video decode

class FrameReader:
    """Streams RGB frames of a video segment at a fixed output frame rate.

    Cropping/scaling happen inside ffmpeg (fast, multi-threaded); a background thread keeps a
    small queue of decoded frames so decoding overlaps with compositing. Long segments of big
    videos decode on the GPU when ``prepare_hw_decode`` proved it works; if the GPU decoder stops
    early, the rest of the segment is read again on the CPU.
    """

    def __init__(self, path: str, start: float, fps: float, out_w: int, out_h: int,
                 crop: tuple[int, int, int, int] | None = None, speed: float = 1.0,
                 duration: float | None = None, prefetch: int = 4, fast_decode: bool = False,
                 hw: bool | None = None, pix_fmt: str = "rgb24"):
        self.path, self.start, self.fps, self.crop, self.speed = str(path), float(start), float(fps), crop, float(speed)
        self.duration, self.prefetch, self.fast_decode = duration, prefetch, fast_decode
        self.w, self.h = int(out_w), int(out_h)
        self.pix_fmt = pix_fmt
        self.channels = 4 if pix_fmt == "rgba" else 3
        self.frame_bytes = self.w * self.h * self.channels
        self.info = probe(self.path)
        if hw is None:
            hw = not fast_decode and (duration is None or duration >= 1.5)
        self.hw = bool(hw) and hw_decode_enabled(self.info)
        self.index = -1
        self.last: np.ndarray | None = None
        self.done = False
        self._produced = 0
        self._spawn(self.start, duration)

    def _spawn(self, start: float, duration: float | None):
        vf = []
        if abs(self.speed - 1.0) > 1e-3:
            vf.append(f"setpts=(PTS-STARTPTS)/{self.speed:.5f}")
        vf.append(f"fps={self.fps:.5f}")
        if self.crop:
            x, y, cw, ch = self.crop
            vf.append(f"crop={int(cw)}:{int(ch)}:{int(x)}:{int(y)}")
        vf.append(f"scale={self.w}:{self.h}:flags=bicubic")
        if self.info.hdr and hdr_tonemap_available():
            # tone-map after dropping frames and scaling down: the float HDR->SDR maths then runs on
            # output-sized frames instead of every 4K source frame (iPhone HDR video: ~5x faster)
            vf.append(TONEMAP)
        args = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-v", "error"]
        if self.fast_decode:  # analysis only: skip the deblocking filter (invisible at thumbnail size)
            args += ["-skip_loop_filter", "all"]
        if self.hw:
            args += HWACCEL_ARGS
        if DECODE_THREADS and not self.fast_decode:
            args += ["-threads", str(DECODE_THREADS), "-filter_threads", str(DECODE_THREADS)]
        args += ["-ss", f"{max(0.0, start):.3f}"]
        if duration is not None:
            args += ["-t", f"{max(0.05, duration * self.speed + 0.25):.3f}"]
        args += ["-i", self.path, "-an", "-sn", "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", self.pix_fmt, "-"]
        self._seg_start, self._seg_duration, self._produced = start, duration, 0
        self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=self.frame_bytes * 2, creationflags=_NO_WINDOW)
        self.queue: queue.Queue = queue.Queue(maxsize=self.prefetch)
        self._thread = threading.Thread(target=self._pump, args=(self.proc, self.queue), daemon=True)
        self._thread.start()

    def _pump(self, proc, q):
        stdout = proc.stdout
        try:
            while True:
                buf = stdout.read(self.frame_bytes)
                if not buf or len(buf) < self.frame_bytes:
                    break
                q.put(np.frombuffer(buf, np.uint8).reshape(self.h, self.w, self.channels))
        except (ValueError, OSError):
            pass
        finally:
            q.put(None)

    def _ended_early(self) -> bool:
        try:
            code = self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            code = -1
        if code != 0:
            return True
        if self._seg_duration is None:
            return False
        expected = self._seg_duration * self.fps
        more_source = self._seg_start + self._seg_duration * self.speed < self.info.duration - 0.3
        return more_source and self._produced < expected - 3

    def _next(self) -> np.ndarray | None:
        global _HW_BROKEN
        if self.done:
            return None
        item = self.queue.get()
        if item is None:
            if self.hw and self._ended_early():
                _HW_BROKEN = True
                _hw_remember(_hw_key(self.info), False)
                log.warning("GPU 디코딩이 중단되어 CPU로 이어서 읽습니다: %s", Path(self.path).name)
                self.hw = False
                consumed = self.index + 1
                self._close_proc()
                rest = None if self.duration is None else max(0.05, self.duration - consumed / self.fps)
                self._spawn(self.start + consumed / self.fps * self.speed, rest)
                return self._next()
            self.done = True
            return None
        self._produced += 1
        return item

    def frame(self, idx: int) -> np.ndarray:
        """Return frame ``idx`` (0-based, relative to the segment start). Holds the last frame past the end."""
        while self.index < idx and not self.done:
            nxt = self._next()
            if nxt is None:
                break
            self.last = nxt
            self.index += 1
        if self.last is None:
            self.last = np.zeros((self.h, self.w, self.channels), np.uint8)
            if self.channels == 4:
                self.last[..., 3] = 255
        return self.last

    def _close_proc(self):
        try:
            self.proc.kill()
        except Exception:
            pass
        try:
            self.proc.stdout.close()
        except Exception:
            pass
        self.proc.wait()

    def close(self):
        self._close_proc()


def grab_frame(path: str, t: float, max_side: int = 640) -> np.ndarray | None:
    info = probe(path)
    if not info.has_video or info.width <= 0:
        return None
    scale = min(1.0, max_side / max(info.width, info.height))
    w = max(2, int(info.width * scale) // 2 * 2)
    h = max(2, int(info.height * scale) // 2 * 2)
    reader = FrameReader(path, max(0.0, t), info.fps, w, h, duration=0.5, hw=False)
    try:
        frame = reader.frame(0)
        return None if reader.done and reader.index < 0 else frame.copy()
    finally:
        reader.close()


def hdr_tonemap_available() -> bool:
    return has_filter("zscale") and has_filter("tonemap")


_PTS_RE = re.compile(r"showinfo.*?\spts_time:\s*(-?[\d.]+)")


def _keyframe_samples(path: str, info: ProbeInfo, w: int, h: int, fps: float, max_frames: int):
    """Analysis frames from the keyframes only (with their real timestamps).

    Phones and action cameras put a keyframe every 0.5-1 s, and decoding just those skips ~97% of
    the decoding work of a 4K HEVC clip. Returns None when keyframes are too sparse to judge the
    clip (then the caller decodes everything at a low frame rate), or when ffmpeg is too old.
    """
    vf = [f"select='isnan(prev_selected_t)+gte(t-prev_selected_t\\,{0.9 / fps:.3f})'",
          f"scale={w}:{h}:flags=bilinear"]
    if info.hdr and hdr_tonemap_available():
        vf.append(TONEMAP)
    vf.append("showinfo")
    args = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-nostats", "-v", "info", "-skip_frame", "nokey",
            "-skip_loop_filter", "all", "-i", str(path), "-an", "-sn", "-dn", "-vf", ",".join(vf),
            "-fps_mode", "passthrough", "-frames:v", str(max_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    try:
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    except OSError:
        return None
    err: list[bytes] = []
    drain = threading.Thread(target=lambda: err.extend(iter(lambda: proc.stderr.read(65536), b"")), daemon=True)
    drain.start()
    size = w * h * 3
    frames = []
    try:
        while True:
            buf = proc.stdout.read(size)
            if not buf or len(buf) < size:
                break
            frames.append(np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy())
    finally:
        proc.stdout.close()
        code = proc.wait()
        drain.join(timeout=5)
    times = [float(m) for m in _PTS_RE.findall(b"".join(err).decode("utf-8", "replace"))]
    n = min(len(times), len(frames))
    if code != 0 or n < max(3.0, info.duration / 3.0):
        return None
    t = np.array(times[:n])
    if t[0] > 0.25:
        t -= t[0]
    return t, frames[:n]


def sample_frames(path: str, fps: float, max_side: int = 320, max_frames: int = 2400):
    """Decode a whole video at a low frame rate/resolution for analysis. Returns (times, frames).

    Sample times are not always evenly spaced (keyframe sampling), so callers use ``times``."""
    info = probe(path)
    if not info.has_video or info.width <= 0:
        return np.zeros(0), []
    scale = min(1.0, max_side / max(info.width, info.height))
    w = max(2, int(info.width * scale) // 2 * 2)
    h = max(2, int(info.height * scale) // 2 * 2)
    if info.duration > 0:
        fps = min(fps, max_frames / info.duration)
    if info.duration >= 6.0 and info.width * info.height >= 1280 * 720:
        got = _keyframe_samples(path, info, w, h, fps, max_frames)
        if got is not None:
            return got
    reader = FrameReader(path, 0.0, fps, w, h, fast_decode=True)
    frames = []
    try:
        idx = 0
        while True:
            fr = reader.frame(idx)
            if reader.done and reader.index < idx:
                break
            frames.append(fr.copy())
            idx += 1
            if idx >= max_frames:
                break
    finally:
        reader.close()
    times = np.arange(len(frames)) / fps
    return times, frames


# --------------------------------------------------------------------------- video encode

# Graphics-chip H.264 encoders, tried in this order. Each is used only after a short test encode on this PC
# (several sessions at once, the output decoded and compared with the input) has passed.
GPU_ENCODERS = {
    "win32": ("h264_nvenc", "h264_qsv", "h264_amf"),
    "darwin": ("h264_videotoolbox",),
    "linux": ("h264_nvenc", "h264_qsv"),
}
_ENC_TESTED: dict[str, bool] = {}


def gpu_bitrate_kbps(width: int, height: int, fps: float) -> int:
    # ~0.25 bit per pixel: 1080p30 -> 15.5 Mbps (YouTube asks for 8 Mbps), plenty for a transparent encode
    return int(max(2500, width * height * fps * 0.25 / 1000))


def encoder_args(enc: dict, fps: float) -> list[str]:
    """ffmpeg output arguments for ``enc`` ({"codec": "libx264", "crf", "preset"} or a GPU codec + bitrate)."""
    codec = enc.get("codec", "libx264")
    gop = str(int(round(fps * 2)))
    pix = "nv12" if codec in ("h264_qsv", "h264_amf", "h264_videotoolbox") else "yuv420p"
    args = ["-vf", f"scale=out_color_matrix=bt709:out_range=tv,format={pix}", "-c:v", codec]
    if codec == "libx264":
        return args + ["-preset", enc.get("preset", "veryfast"), "-crf", str(enc.get("crf", 18)), "-profile:v", "high",
                       "-g", gop, "-bf", "2"]
    br = int(enc.get("bitrate") or 15000)
    rate = ["-b:v", f"{br}k", "-maxrate", f"{int(br * 1.6)}k", "-bufsize", f"{br * 2}k", "-g", gop]
    if codec == "h264_nvenc":
        return args + ["-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "19", "-profile:v", "high", "-bf", "2",
                       "-spatial-aq", "1"] + rate
    if codec == "h264_qsv":
        return args + ["-preset", "medium", "-profile:v", "high"] + rate
    if codec == "h264_amf":
        return args + ["-quality", "quality", "-rc", "vbr_peak", "-profile:v", "high"] + rate
    if codec == "h264_videotoolbox":
        return args + ["-profile:v", "high", "-allow_sw", "0"] + rate
    return args + rate


def _enc_memory_path() -> Path:
    from .utils import CACHE_DIR

    return CACHE_DIR / "gpu_encode.json"


def _gpu_encode_test(codec: str, sessions: int, width: int, height: int, fps: float) -> bool:
    """Encode 1 s of test pattern in ``sessions`` parallel ffmpeg processes (render workers each hold one
    encoder, and consumer GPUs limit how many run at once); then decode one result and compare."""
    import tempfile

    enc = {"codec": codec, "bitrate": gpu_bitrate_kbps(width, height, fps)}
    src = ["-f", "lavfi", "-i", f"testsrc2=s={width}x{height}:r={fps}:d=1"]
    tmpdir = tempfile.mkdtemp(prefix="aivideo_enc_")
    try:
        outs = [str(Path(tmpdir) / f"t{k}.mp4") for k in range(max(1, sessions))]
        procs = [subprocess.Popen([ffmpeg_exe(), "-hide_banner", "-nostdin", "-v", "error", "-y", *src,
                                   *encoder_args(enc, fps), "-an", o],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
                 for o in outs]
        ok = True
        for pr in procs:
            try:
                _, err = pr.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                pr.kill()
                ok = False
                continue
            if pr.returncode != 0:
                log.debug("GPU encode test %s: %s", codec, err.decode("utf-8", "replace")[-300:])
                ok = False
        if not ok or not all(Path(o).exists() and Path(o).stat().st_size > 1000 for o in outs):
            return False
        size = f"{width // 4 // 2 * 2}x{height // 4 // 2 * 2}"
        grab = lambda a: subprocess.run([ffmpeg_exe(), "-v", "error", *a, "-frames:v", "10", "-s", size, "-f", "rawvideo",
                                         "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        creationflags=_NO_WINDOW, timeout=60).stdout
        got, ref = grab(["-i", outs[0]]), grab(src)
        n = min(len(got), len(ref))
        if n == 0 or len(got) < len(ref) * 0.9:
            return False
        diff = np.frombuffer(got[:n], np.uint8).astype(np.float32) - np.frombuffer(ref[:n], np.uint8).astype(np.float32)
        psnr = 10 * np.log10(255.0 ** 2 / max(1e-6, float((diff ** 2).mean())))
        log.debug("GPU encode test %s x%d: %.1f dB", codec, sessions, psnr)
        return bool(psnr >= 28.0)
    except Exception as exc:
        log.debug("GPU encode test %s failed: %s", codec, exc)
        return False
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def pick_encoder(base: dict, width: int, height: int, fps: float, sessions: int) -> dict:
    """The encoder for a render: a GPU encoder when ``base`` allows it (draft/standard quality) and one
    passed the test on this PC, else x264 as configured. AIVIDEO_HWENC=off always uses x264."""
    enc = {"codec": "libx264", **{k: v for k, v in base.items() if k in ("crf", "preset")}}
    if not base.get("gpu") or os.environ.get("AIVIDEO_HWENC", "auto").strip().lower() in ("0", "off", "no", "false"):
        return enc
    import sys

    try:
        mem = json.loads(_enc_memory_path().read_text(encoding="utf-8"))
    except Exception:
        mem = {}
    platform = "win32" if sys.platform == "win32" else "darwin" if sys.platform == "darwin" else "linux"
    for codec in GPU_ENCODERS.get(platform, ()):
        if not has_encoder(codec):
            continue
        key = f"{ffmpeg_exe()}|{codec}|{sessions}"
        if key not in _ENC_TESTED:
            known = mem.get(key)
            if known and time.time() - float(known[1]) < 14 * 86400:
                _ENC_TESTED[key] = bool(known[0])
            else:
                _ENC_TESTED[key] = _gpu_encode_test(codec, sessions, width, height, fps)
                mem[key] = [_ENC_TESTED[key], time.time()]
                try:
                    path = _enc_memory_path()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_name(f"gpu_encode.{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(mem), encoding="utf-8")
                    os.replace(tmp, path)
                except Exception:
                    pass
        if _ENC_TESTED[key]:
            log.info("GPU 영상 인코딩 사용: %s", codec)
            return {"codec": codec, "bitrate": gpu_bitrate_kbps(width, height, fps), "fallback": enc}
    return enc


def forget_gpu_encoder(enc: dict, sessions: int) -> None:
    """A GPU encoder failed during a real render: don't pick it again for two weeks."""
    key = f"{ffmpeg_exe()}|{enc.get('codec')}|{sessions}"
    _ENC_TESTED[key] = False
    try:
        path = _enc_memory_path()
        mem = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        mem[key] = [False, time.time()]
        path.write_text(json.dumps(mem), encoding="utf-8")
    except Exception:
        pass


class VideoWriter:
    def __init__(self, path: str, width: int, height: int, fps: float, enc: dict | None = None, threads: int = 0):
        self.path = str(path)
        self.w, self.h = int(width), int(height)
        enc = enc or {"codec": "libx264", "crf": 18, "preset": "medium"}
        args = [
            ffmpeg_exe(), "-hide_banner", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}", "-r", f"{fps}", "-i", "-",
            *encoder_args(enc, fps),
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        ]
        if threads and enc.get("codec", "libx264") == "libx264":
            args += ["-threads", str(threads)]
        args += ["-movflags", "+faststart", "-an", self.path]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
        self._stderr: list[bytes] = []
        self._err_thread = threading.Thread(target=self._drain, daemon=True)
        self._err_thread.start()

    def _drain(self):
        for chunk in iter(lambda: self.proc.stderr.read(4096), b""):
            self._stderr.append(chunk)

    def write(self, frame: np.ndarray):
        if frame.shape[0] != self.h or frame.shape[1] != self.w:
            raise ValueError(f"frame size {frame.shape} != {self.h}x{self.w}")
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).data)
        except (BrokenPipeError, OSError) as exc:
            self.proc.wait()
            raise FFmpegError("인코더가 중단되었습니다: " + b"".join(self._stderr).decode("utf-8", "replace")[-1500:]) from exc

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        code = self.proc.wait()
        self._err_thread.join(timeout=5)
        if code != 0:
            raise FFmpegError("인코딩 실패: " + b"".join(self._stderr).decode("utf-8", "replace")[-1500:])


# --------------------------------------------------------------------------- audio

def read_audio(path: str, start: float = 0.0, duration: float | None = None, sr: int = 48000,
               channels: int = 2) -> np.ndarray:
    args = ["-v", "error", "-ss", f"{max(0.0, start):.3f}"]
    if duration is not None:
        args += ["-t", f"{max(0.01, duration):.3f}"]
    args += ["-i", str(path), "-vn", "-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-"]
    proc = run(args, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros((0, channels), np.float32)
    data = np.frombuffer(proc.stdout, np.float32)
    data = data[: len(data) // channels * channels]
    return data.reshape(-1, channels).copy()


def write_wav(path: str, audio: np.ndarray, sr: int = 48000) -> None:
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    rng = np.random.default_rng(1234)
    dither = (rng.random(audio.shape) - rng.random(audio.shape)) / 32768.0  # TPDF dither
    pcm = np.clip((audio + dither) * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        data = read_audio(path, sr=sr, channels=ch)
        return data, sr
    data = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    return data.reshape(-1, ch), sr


def mux(video_path: str, audio_wav: str | None, out_path: str, audio_bitrate: str = "192k") -> None:
    args = ["-v", "error", "-y", "-i", str(video_path)]
    if audio_wav:
        args += ["-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", audio_bitrate,
                 "-ar", "48000"]
    args += ["-c:v", "copy", "-movflags", "+faststart", "-shortest", str(out_path)]
    run(args)


def concat_videos(parts: list[str], out_path: str, workdir: str) -> None:
    list_file = Path(workdir) / "concat.txt"
    with open(list_file, "w", encoding="utf-8") as fh:
        for p in parts:
            safe = str(Path(p).resolve()).replace("'", "'\\''")
            fh.write(f"file '{safe}'\n")
    run(["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy",
         "-movflags", "+faststart", str(out_path)])
