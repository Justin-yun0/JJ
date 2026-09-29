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


@functools.lru_cache(maxsize=1)
def has_filter(name: str) -> bool:
    try:
        out = run(["-filters"], check=False).stdout.decode("utf-8", "replace")
    except Exception:
        return False
    return re.search(rf"\s{re.escape(name)}\s", out) is not None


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


# --------------------------------------------------------------------------- video decode

class FrameReader:
    """Streams RGB frames of a video segment at a fixed output frame rate.

    Cropping/scaling happen inside ffmpeg (fast, multi-threaded); a background thread keeps a
    small queue of decoded frames so decoding overlaps with compositing.
    """

    def __init__(self, path: str, start: float, fps: float, out_w: int, out_h: int,
                 crop: tuple[int, int, int, int] | None = None, speed: float = 1.0,
                 duration: float | None = None, prefetch: int = 6):
        self.w, self.h = int(out_w), int(out_h)
        self.frame_bytes = self.w * self.h * 3
        vf = []
        info = probe(str(path))
        if info.hdr and has_filter("zscale") and has_filter("tonemap"):
            vf.append(TONEMAP)
        if abs(speed - 1.0) > 1e-3:
            vf.append(f"setpts=(PTS-STARTPTS)/{speed:.5f}")
        vf.append(f"fps={fps:.5f}")
        if crop:
            x, y, cw, ch = crop
            vf.append(f"crop={int(cw)}:{int(ch)}:{int(x)}:{int(y)}")
        vf.append(f"scale={self.w}:{self.h}:flags=bicubic")
        args = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-v", "error", "-ss", f"{max(0.0, start):.3f}"]
        if duration is not None:
            args += ["-t", f"{max(0.05, duration * speed + 0.25):.3f}"]
        args += ["-i", str(path), "-an", "-sn", "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=self.frame_bytes * 2, creationflags=_NO_WINDOW)
        self.queue: queue.Queue = queue.Queue(maxsize=prefetch)
        self.index = -1
        self.last: np.ndarray | None = None
        self.done = False
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self):
        stdout = self.proc.stdout
        try:
            while True:
                buf = stdout.read(self.frame_bytes)
                if not buf or len(buf) < self.frame_bytes:
                    break
                self.queue.put(np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3))
        except (ValueError, OSError):
            pass
        finally:
            self.queue.put(None)

    def _next(self) -> np.ndarray | None:
        if self.done:
            return None
        item = self.queue.get()
        if item is None:
            self.done = True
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
            self.last = np.zeros((self.h, self.w, 3), np.uint8)
        return self.last

    def close(self):
        try:
            self.proc.kill()
        except Exception:
            pass
        try:
            self.proc.stdout.close()
        except Exception:
            pass
        self.proc.wait()


def grab_frame(path: str, t: float, max_side: int = 640) -> np.ndarray | None:
    info = probe(path)
    if not info.has_video or info.width <= 0:
        return None
    scale = min(1.0, max_side / max(info.width, info.height))
    w = max(2, int(info.width * scale) // 2 * 2)
    h = max(2, int(info.height * scale) // 2 * 2)
    reader = FrameReader(path, max(0.0, t), info.fps, w, h, duration=0.5)
    try:
        frame = reader.frame(0)
        return None if reader.done and reader.index < 0 else frame.copy()
    finally:
        reader.close()


def sample_frames(path: str, fps: float, max_side: int = 320, max_frames: int = 2400):
    """Decode a whole video at a low frame rate/resolution for analysis. Returns (times, frames)."""
    info = probe(path)
    if not info.has_video or info.width <= 0:
        return np.zeros(0), []
    scale = min(1.0, max_side / max(info.width, info.height))
    w = max(2, int(info.width * scale) // 2 * 2)
    h = max(2, int(info.height * scale) // 2 * 2)
    if info.duration > 0:
        fps = min(fps, max_frames / info.duration)
    reader = FrameReader(path, 0.0, fps, w, h)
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

class VideoWriter:
    def __init__(self, path: str, width: int, height: int, fps: float, crf: int = 18,
                 preset: str = "medium", threads: int = 0):
        self.path = str(path)
        self.w, self.h = int(width), int(height)
        args = [
            ffmpeg_exe(), "-hide_banner", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}", "-r", f"{fps}", "-i", "-",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-profile:v", "high",
            "-g", str(int(round(fps * 2))), "-bf", "2",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        ]
        if threads:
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
