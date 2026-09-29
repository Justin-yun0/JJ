"""Synthetic but realistic test media: large EXIF-dated photos (incl. rotated portrait shots),
landscape + phone-vertical videos with audio. Used by the test-suite and for local QA."""
from __future__ import annotations

import math
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from aivideo import ffmpeg


def _scene(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, h)[:, None]
    top = rng.uniform(40, 220, 3)
    bottom = rng.uniform(20, 200, 3)
    sky = (top[None, None, :] * (1 - yy[..., None]) + bottom[None, None, :] * yy[..., None])
    img = np.repeat(sky, w, axis=1).astype(np.float32)
    horizon = int(h * rng.uniform(0.45, 0.7))
    ground = rng.uniform(30, 160, 3)
    img[horizon:] = img[horizon:] * 0.3 + ground * 0.7
    noise = rng.normal(0, 6, (h // 8, w // 8, 3))
    img += np.kron(noise, np.ones((8, 8, 1)))[:h, :w]
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pil)
    for _ in range(14):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(0.02, 0.12) * w
        col = tuple(int(c) for c in rng.uniform(0, 255, 3))
        if rng.random() < 0.5:
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        else:
            d.rectangle([cx - r, cy - r * 0.6, cx + r, cy + r * 0.6], fill=col)
    # a simple "person" (head + body) to give the subject detector something
    px, py = rng.uniform(0.3, 0.7) * w, horizon
    d.ellipse([px - 0.04 * w, py - 0.28 * h, px + 0.04 * w, py - 0.28 * h + 0.08 * w], fill=(230, 190, 160))
    d.rectangle([px - 0.05 * w, py - 0.28 * h + 0.08 * w, px + 0.05 * w, py], fill=tuple(int(c) for c in rng.uniform(0, 255, 3)))
    return pil.filter(ImageFilter.GaussianBlur(1.2))


def make_photo(path: Path, w: int, h: int, seed: int, when: datetime, orientation: int = 1) -> Path:
    img = _scene(w, h, seed)
    if orientation == 6:  # stored rotated: viewer must rotate 90 deg clockwise
        img = img.transpose(Image.ROTATE_90)
    exif = Image.Exif()
    exif[0x0112] = orientation
    exif[306] = when.strftime("%Y:%m:%d %H:%M:%S")
    exif.get_ifd(0x8769)[36867] = when.strftime("%Y:%m:%d %H:%M:%S")
    img.save(path, "JPEG", quality=90, exif=exif)
    return path


def make_video(path: Path, w: int, h: int, seconds: float, seed: int, vertical_meta: bool = False,
               fps: int = 30, tone: float = 330.0) -> Path:
    src = f"testsrc2=size={w}x{h}:rate={fps}" if seed % 2 == 0 else f"mandelbrot=size={w}x{h}:rate={fps}"
    args = ["-v", "error", "-y", "-f", "lavfi", "-i", src, "-f", "lavfi", "-i",
            f"sine=frequency={tone}:sample_rate=48000", "-t", f"{seconds}", "-c:v", "libx264", "-preset", "ultrafast",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest"]
    if vertical_meta:
        args += ["-metadata:s:v:0", "rotate=90"]
    ffmpeg.run(args + [str(path)])
    return path


def make_set(folder: Path, n_photos: int = 8, videos: bool = True, days: int = 2) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    base = datetime(2025, 7, 12, 9, 30)
    for k in range(n_photos):
        when = base + timedelta(days=(k * days) // max(1, n_photos), minutes=37 * k)
        if k % 4 == 3:
            make_photo(folder / f"IMG_{k:04d}.jpg", 3000, 4000, k, when)              # portrait
        elif k % 4 == 2:
            make_photo(folder / f"IMG_{k:04d}.jpg", 4000, 3000, k, when, orientation=6)  # rotated via EXIF
        else:
            make_photo(folder / f"IMG_{k:04d}.jpg", 4032, 3024, k, when)
    if videos:
        make_video(folder / "clip_landscape.mp4", 1280, 720, 7.0, 0)
        make_video(folder / "clip_vertical.mp4", 720, 1280, 5.0, 1)
    return folder
