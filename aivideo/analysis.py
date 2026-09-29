"""Computer-vision analysis: quality scoring, faces, saliency, duplicates, video highlights."""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields

import cv2
import numpy as np

from . import ffmpeg
from .media import MediaItem, ensure_proxy, load_image, proxy_path
from .utils import ASSETS_DIR, CACHE_DIR, file_fingerprint, log, quiet_opencv

ANALYSIS_VERSION = 5
quiet_opencv()


# --------------------------------------------------------------------------- faces

class FaceDetector:
    """YuNet (OpenCV DNN) face detector. Thread-local instances; silently disabled if unavailable."""

    _local = threading.local()
    MODEL = ASSETS_DIR / "models" / "face_detection_yunet_2023mar.onnx"

    @classmethod
    def available(cls) -> bool:
        return hasattr(cv2, "FaceDetectorYN") and cls.MODEL.exists()

    @classmethod
    def detect(cls, rgb: np.ndarray, min_score: float = 0.75) -> list[tuple[float, float, float, float, float]]:
        if not cls.available():
            return []
        h, w = rgb.shape[:2]
        det = getattr(cls._local, "det", None)
        try:
            if det is None:
                det = cv2.FaceDetectorYN.create(str(cls.MODEL), "", (w, h), min_score, 0.3, 50)
                cls._local.det = det
            det.setInputSize((w, h))
            det.setScoreThreshold(min_score)
            _, faces = det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        except cv2.error:
            return []
        out = []
        if faces is not None:
            for f in faces:
                x, y, fw, fh, score = float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])
                if fw < 8 or fh < 8:
                    continue
                out.append((max(0.0, x / w), max(0.0, y / h), fw / w, fh / h, score))
        return out


# --------------------------------------------------------------------------- primitive metrics

def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def sharpness_norm(v: float) -> float:
    return float(np.clip((math.log10(v + 1.0) - 1.3) / 1.4, 0.0, 1.0))


def colorfulness(rgb: np.ndarray) -> float:
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def dhash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def saliency_box(rgb: np.ndarray) -> tuple[tuple[float, float], tuple[float, float, float, float]]:
    """Spectral-residual saliency (Hou & Zhang 2007). Returns (focus point, box), both normalised."""
    gray = cv2.cvtColor(cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    f = np.fft.fft2(gray.astype(np.float32))
    log_amp = np.log(np.abs(f) + 1e-6)
    phase = np.angle(f)
    residual = log_amp - cv2.blur(log_amp, (3, 3))
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    sal = cv2.GaussianBlur(sal.astype(np.float32), (9, 9), 2.5)
    # reduce border bias
    yy, xx = np.mgrid[0:64, 0:64]
    center = np.exp(-(((xx - 31.5) / 40) ** 2 + ((yy - 31.5) / 40) ** 2))
    sal *= 0.55 + 0.45 * center
    thr = np.quantile(sal, 0.88)
    mask = sal >= thr
    if mask.sum() < 4:
        return (0.5, 0.45), (0.25, 0.2, 0.75, 0.8)
    wts = sal * mask
    cy = float((wts * yy).sum() / wts.sum()) / 63
    cx = float((wts * xx).sum() / wts.sum()) / 63
    ys, xs = np.where(mask)
    box = (xs.min() / 63, ys.min() / 63, xs.max() / 63, ys.max() / 63)
    fx = 0.7 * cx + 0.3 * 0.5
    fy = 0.7 * cy + 0.3 * 0.45
    return (fx, fy), box


def scene_tags(rgb: np.ndarray, faces: list, luma: float) -> list[str]:
    hsv = cv2.cvtColor(cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    tags = []
    if faces:
        tags.append("people")
        if len(faces) >= 3:
            tags.append("group")
        if max(f[2] * f[3] for f in faces) > 0.04:
            tags.append("portrait")
    if luma < 0.22:
        tags.append("night")
    elif luma > 0.62:
        tags.append("bright")
    green = ((h >= 30) & (h <= 85) & (s > 60) & (v > 40)).mean()
    blue_top = ((h >= 90) & (h <= 130) & (s > 45) & (v > 60))[:48].mean()
    warm = (((h <= 18) | (h >= 165)) & (s > 90) & (v > 90)).mean()
    if green > 0.25:
        tags.append("nature")
    if blue_top > 0.3:
        tags.append("sky")
    if warm > 0.22 and "people" not in tags:
        tags.append("warm")
    return tags


def exposure_quality(luma: float, clip_hi: float, clip_lo: float) -> float:
    q = 1.0 - min(1.0, abs(luma - 0.47) * 2.1)
    q -= max(0.0, clip_hi - 0.08) * 1.5 + max(0.0, clip_lo - 0.15) * 1.2
    return float(np.clip(q, 0.0, 1.0))


def analyze_frame(rgb: np.ndarray, detect_faces: bool = True) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    luma = float(np.median(gray)) / 255.0
    mean_luma = float(gray.mean()) / 255.0
    clip_hi = float((gray > 250).mean())
    clip_lo = float((gray < 6).mean())
    sharp = sharpness(gray)
    col = colorfulness(rgb[::2, ::2])
    faces = FaceDetector.detect(rgb) if detect_faces else []
    if faces:
        wsum = sum(f[2] * f[3] for f in faces)
        fx = sum((f[0] + f[2] / 2) * f[2] * f[3] for f in faces) / wsum
        fy = sum((f[1] + f[3] / 2) * f[2] * f[3] for f in faces) / wsum
        x0 = min(f[0] for f in faces)
        y0 = min(f[1] for f in faces)
        x1 = max(f[0] + f[2] for f in faces)
        y1 = max(f[1] + f[3] for f in faces)
        # grow the face box to include hair/shoulders
        bw, bh = x1 - x0, y1 - y0
        box = (max(0.0, x0 - bw * 0.35), max(0.0, y0 - bh * 0.45), min(1.0, x1 + bw * 0.35), min(1.0, y1 + bh * 0.9))
        focus = (fx, fy)
    else:
        focus, box = saliency_box(rgb)
    means = rgb.reshape(-1, 3).mean(axis=0) / 255.0
    return {
        "luma": luma, "mean_luma": mean_luma, "clip_hi": clip_hi, "clip_lo": clip_lo, "sharp": sharp,
        "colorful": col, "faces": faces, "focus": focus, "box": box, "mean_rgb": tuple(float(m) for m in means),
        "dhash": dhash(gray), "tags": scene_tags(rgb, faces, mean_luma),
    }


def frame_score(m: dict) -> float:
    s = sharpness_norm(m["sharp"])
    e = exposure_quality(m["luma"], m["clip_hi"], m["clip_lo"])
    c = float(np.clip(m["colorful"] / 85.0, 0, 1))
    f = 0.0
    if m["faces"]:
        area = max(fc[2] * fc[3] for fc in m["faces"])
        f = min(1.0, 0.6 + area * 6)
    return 0.34 * s + 0.26 * e + 0.15 * c + 0.25 * f


# --------------------------------------------------------------------------- items

def _cache_key(item: MediaItem) -> str:
    raw = f"{file_fingerprint(item.path)}|{ANALYSIS_VERSION}|{FaceDetector.available()}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


_CACHED_FIELDS = ["score", "sharpness", "brightness", "colorfulness", "faces", "focus", "subject", "tags", "dhash",
                  "mean_rgb", "luma_median", "motion", "sample_times", "sample_scores", "scene_cuts", "best_time",
                  "sample_hashes"]


def _load_cache(item: MediaItem) -> bool:
    try:
        path = CACHE_DIR / "analysis" / f"{_cache_key(item)}.json"
        if not path.exists():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        names = {f.name for f in fields(MediaItem)}
        for k, v in data.items():
            if k in names:
                setattr(item, k, tuple(v) if k in ("focus", "subject", "mean_rgb") else v)
        return True
    except Exception:
        return False


def _save_cache(item: MediaItem) -> None:
    try:
        d = CACHE_DIR / "analysis"
        d.mkdir(parents=True, exist_ok=True)
        data = {k: getattr(item, k) for k in _CACHED_FIELDS}
        (d / f"{_cache_key(item)}.json").write_text(json.dumps(data), encoding="utf-8")
    except Exception as exc:  # cache is best effort
        log.debug("analysis cache write failed: %s", exc)


def analyze_image(item: MediaItem) -> None:
    if proxy_path(item.path) is not None:        # HEIC etc.: decode once, keep a fast JPEG copy for the edit
        ensure_proxy(item.path)
    rgb = load_image(item.path, max_side=640)
    item._thumb = rgb
    m = analyze_frame(rgb)
    item.sharpness = m["sharp"]
    item.brightness = m["mean_luma"]
    item.luma_median = m["luma"]
    item.colorfulness = m["colorful"]
    item.faces = [list(f) for f in m["faces"]]
    item.focus = tuple(float(v) for v in m["focus"])
    item.subject = tuple(float(v) for v in m["box"])
    item.tags = m["tags"]
    item.dhash = m["dhash"]
    item.mean_rgb = m["mean_rgb"]
    item.score = frame_score(m)


def analyze_video(item: MediaItem) -> None:
    rate = 2.0 if item.duration <= 300 else max(0.25, 600.0 / item.duration)
    times, frames = ffmpeg.sample_frames(item.path, rate, max_side=320)
    if not frames:
        item.score = 0.2
        return
    n = len(frames)
    face_every = max(1, n // 60)
    metrics = []
    prev_small = None
    motions = []
    hists = []
    for i, fr in enumerate(frames):
        m = analyze_frame(fr, detect_faces=(i % face_every == 0))
        small = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY), (80, 45), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev_small is None:
            motions.append(0.0)
        else:  # samples may be 1 s apart (keyframes): express motion per half second like the 2 fps grid
            gap = max(0.5, float(times[i] - times[i - 1]))
            motions.append(float(np.abs(small - prev_small).mean()) / 255.0 * (0.5 / gap) ** 0.7)
        prev_small = small
        hsv = cv2.cvtColor(fr, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256])
        hists.append(cv2.normalize(hist, hist).flatten())
        metrics.append(m)
    motions = np.array(motions)
    if n > 1:
        motions[0] = motions[1]
    # scene cuts (hard cuts inside the file, e.g. screen recordings or pre-edited clips)
    dists = np.array([0.0] + [cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA) for i in range(1, n)])
    med = float(np.median(dists)) if n > 2 else 0.0
    cuts = [float(times[i]) for i in range(1, n) if dists[i] > max(0.45, med * 4)]
    # audio energy
    audio_n = np.zeros(n)
    if item.has_audio:
        mono = ffmpeg.read_audio(item.path, sr=16000, channels=1)[:, 0] if item.has_audio else np.zeros(0)
        if len(mono):
            edges = np.concatenate([[0.0], (times[1:] + times[:-1]) / 2, [times[-1] + 0.5]])
            for i in range(n):
                seg = mono[int(edges[i] * 16000):int(edges[i + 1] * 16000)]
                if len(seg):
                    audio_n[i] = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-5)
            lo, hi = np.percentile(audio_n, 10), np.percentile(audio_n, 95)
            audio_n = np.clip((audio_n - lo) / max(1e-3, hi - lo), 0, 1)
    # moderate motion is interesting; extreme motion is usually shake
    motion_n = np.clip(motions / 0.06, 0, 1) * np.clip(1.4 - motions / 0.12, 0.2, 1.0)
    base = np.array([frame_score(m) for m in metrics])
    scores = 0.62 * base + 0.23 * motion_n + 0.15 * audio_n
    edge = times < 0.4
    edge |= times > item.duration - 0.5
    scores[edge] *= 0.75
    item.sample_times = [float(t) for t in times]
    item.sample_scores = [float(s) for s in scores]
    item.scene_cuts = cuts
    item.sample_hashes = [int(m["dhash"]) for m in metrics]
    item.motion = float(np.median(motions))
    best = int(np.argmax(scores))
    item.best_time = float(times[best])
    item._thumb = frames[best]
    bm = metrics[best]
    top = np.sort(scores)[::-1][: max(1, n // 3)]
    item.score = float(top.mean())
    item.sharpness = float(np.median([m["sharp"] for m in metrics]))
    item.brightness = float(np.mean([m["mean_luma"] for m in metrics]))
    item.luma_median = float(np.median([m["luma"] for m in metrics]))
    item.colorfulness = float(np.median([m["colorful"] for m in metrics]))
    item.mean_rgb = tuple(float(x) for x in np.mean([m["mean_rgb"] for m in metrics], axis=0))
    face_frames = [m for m in metrics if m["faces"]]
    if face_frames:
        fx = float(np.median([m["focus"][0] for m in face_frames]))
        fy = float(np.median([m["focus"][1] for m in face_frames]))
        boxes = np.array([m["box"] for m in face_frames])
        item.subject = (float(np.percentile(boxes[:, 0], 20)), float(np.percentile(boxes[:, 1], 20)),
                        float(np.percentile(boxes[:, 2], 80)), float(np.percentile(boxes[:, 3], 80)))
        item.focus = (fx, fy)
        item.faces = [list(f) for f in bm["faces"]] or [list(f) for f in face_frames[0]["faces"]]
    else:
        item.focus = tuple(float(v) for v in np.median([m["focus"] for m in metrics], axis=0))
        item.subject = tuple(float(v) for v in np.median([m["box"] for m in metrics], axis=0))
        item.faces = []
    item.tags = bm["tags"]
    item.dhash = bm["dhash"]


def analyze_items(items: list[MediaItem], progress=None, workers: int = 0) -> None:
    total = len(items)
    done = [0]
    lock = threading.Lock()

    def work(item: MediaItem):
        if _load_cache(item):
            if item.kind == "image":
                ensure_proxy(item.path)
        else:
            try:
                (analyze_image if item.kind == "image" else analyze_video)(item)
                _save_cache(item)
            except Exception as exc:
                log.warning("분석 실패 %s: %s", item.name, exc)
                item.score = 0.3
        th = item._thumb
        if th is not None and max(th.shape[:2]) > 400:
            s = 400 / max(th.shape[:2])
            item._thumb = cv2.resize(th, (int(th.shape[1] * s), int(th.shape[0] * s)), interpolation=cv2.INTER_AREA)
        with lock:
            done[0] += 1
            if progress:
                progress(done[0] / max(1, total), f"분석 중 {done[0]}/{total}: {item.name}")

    workers = workers or min(8, (os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(work, items))


def remove_duplicates(items: list[MediaItem]) -> list[MediaItem]:
    """Drop near-identical photos (bursts, re-saved copies), keeping the best-scoring one."""
    keep: list[MediaItem] = []
    for item in sorted(items, key=lambda x: -x.score):
        dup = False
        if item.kind == "image":
            for k in keep:
                if k.kind != "image":
                    continue
                d = hamming(item.dhash, k.dhash)
                close_time = (item.timestamp and k.timestamp and abs((item.timestamp - k.timestamp).total_seconds()) < 4)
                if d <= 4 or (close_time and d <= 12):
                    dup = True
                    break
        if not dup:
            keep.append(item)
    removed = len(items) - len(keep)
    if removed:
        log.info("중복/연속 촬영 사진 %d장 제외", removed)
    kept_ids = {k.id for k in keep}
    return [i for i in items if i.id in kept_ids]


# --------------------------------------------------------------------------- highlight windows

def best_windows(item: MediaItem, length: float, count: int = 1, avoid: list[tuple[float, float]] | None = None
                 ) -> list[tuple[float, float]]:
    """Pick up to ``count`` non-overlapping windows of ``length`` seconds with the highest interest score."""
    dur = item.duration
    if dur <= length + 0.05 or not item.sample_times:
        return [(0.0, min(dur, max(length, 0.1)))]
    times = np.array(item.sample_times)
    scores = np.array(item.sample_scores)
    step = 0.25
    starts = np.arange(0.0, max(0.0, dur - length) + 1e-6, step)
    cuts = np.array(item.scene_cuts)
    cand = []
    for s in starts:
        e = s + length
        mask = (times >= s) & (times < e)
        val = float(scores[mask].mean()) if mask.any() else float(np.interp(s + length / 2, times, scores))
        if len(cuts):
            inside = cuts[(cuts > s + 0.3) & (cuts < e - 0.3)]
            val -= 0.25 * len(inside)
        cand.append((val, s))
    cand.sort(reverse=True)
    chosen: list[tuple[float, float]] = []
    blocked = list(avoid or [])
    for val, s in cand:
        e = s + length
        if any(not (e <= b0 - 0.5 or s >= b1 + 0.5) for b0, b1 in blocked):
            continue
        chosen.append((float(s), float(e)))
        blocked.append((s, e))
        if len(chosen) >= count:
            break
    return sorted(chosen) or [(0.0, length)]
