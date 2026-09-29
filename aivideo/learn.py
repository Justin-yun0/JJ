"""Learn an editing style from reference videos (e.g. top-performing videos you have the rights to).

Measured per reference video:
  * pacing      - hard-cut and dissolve detection -> average shot length, cuts per minute, dissolve share
  * colour      - saturation, contrast, warmth, black level (fade), letterbox bars
  * motion      - average frame-to-frame motion
  * music       - tempo (BPM) of the soundtrack
The averages are mapped onto the closest built-in preset and written as a style JSON that
``aivideo make --style learned.json`` uses directly.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import ffmpeg
from .audio.beats import analyze_music
from .media import VIDEO_EXT, scan_inputs
from .styles import get_style
from .utils import log


def measure_video(path: str, rate: float = 8.0) -> dict:
    info = ffmpeg.probe(path)
    times, frames = ffmpeg.sample_frames(path, rate, max_side=240, max_frames=6000)
    if len(frames) < 4:
        raise ValueError(f"영상이 너무 짧습니다: {path}")
    rate = 1.0 / (times[1] - times[0]) if len(times) > 1 else rate
    sats, contrasts, warm, blacks, motion, bars = [], [], [], [], [], []
    prev = None
    for fr in frames:
        gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
        # letterbox: fraction of fully dark rows at top+bottom
        rows = gray.mean(axis=1)
        dark = rows < 12
        top = int(np.argmax(~dark)) if (~dark).any() else 0
        bottom = int(np.argmax(~dark[::-1])) if (~dark).any() else 0
        bars.append((top + bottom) / len(rows))
        core = fr[top:len(rows) - bottom] if len(rows) - bottom > top + 4 else fr
        hsv_c = cv2.cvtColor(core, cv2.COLOR_RGB2HSV)
        g = cv2.cvtColor(core, cv2.COLOR_RGB2GRAY)
        sats.append(float(hsv_c[..., 1].mean()) / 255)
        contrasts.append(float(g.std()) / 255)
        warm.append(float(core[..., 0].astype(np.float32).mean() - core[..., 2].astype(np.float32).mean()) / 255)
        blacks.append(float(np.percentile(g, 2)) / 255)
        small = cv2.resize(g, (64, 36)).astype(np.float32)
        motion.append(0.0 if prev is None else float(np.abs(small - prev).mean()) / 255)
        prev = small
    thumbs = [cv2.resize(fr, (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 for fr in frames]
    n = len(thumbs)
    diff = np.array([0.0] + [float(np.abs(thumbs[i] - thumbs[i - 1]).mean()) for i in range(1, n)])
    med = float(np.median(diff))
    thr = max(0.035, med * 3.0)
    # group consecutive high-difference frames into transition events
    events, i = [], 1
    while i < n:
        if diff[i] > thr:
            j = i
            while j + 1 < n and diff[j + 1] > thr * 0.6 and j - i < int(rate * 2):
                j += 1
            events.append((i, j))
            i = j + 1
        else:
            i += 1
    cuts, n_soft = [], 0
    for a, b in events:
        before, after = thumbs[a - 1], thumbs[min(n - 1, b)]
        change = float(np.abs(after - before).mean())
        if change < max(0.05, thr * 0.8):
            continue                      # motion inside a shot, not a new shot
        cuts.append(a)
        if b - a >= 2:
            # dissolve test: are the in-between frames a linear mix of the frames around the event?
            delta = (after - before).ravel()
            denom = float(delta @ delta) + 1e-9
            resid = []
            for k in range(a, b):
                x = (thumbs[k] - before).ravel()
                alpha = float(np.clip((x @ delta) / denom, 0, 1))
                resid.append(float(np.abs(x - alpha * delta).mean()) / (change + 1e-9))
            if np.median(resid) < 0.45:
                n_soft += 1
    duration = info.duration or len(frames) / rate
    shots = max(1, len(cuts) + 1)
    bpm = None
    if info.has_audio:
        try:
            bpm = float(analyze_music(path).bpm)
        except Exception as exc:  # music analysis is optional
            log.debug("tempo failed: %s", exc)
    return {
        "file": Path(path).name, "duration": duration, "avg_shot": duration / shots,
        "cuts_per_min": 60 * len(cuts) / max(1.0, duration), "dissolve_share": n_soft / max(1, len(cuts)),
        "saturation": float(np.mean(sats)), "contrast": float(np.mean(contrasts)), "warmth": float(np.mean(warm)),
        "black": float(np.median(blacks)), "motion": float(np.mean(motion[1:])) if len(motion) > 1 else 0.0,
        "letterbox": float(np.median(bars)), "aspect": (info.width / info.height) if info.height else 16 / 9,
        "bpm": bpm,
    }


def _closest_base(m: dict) -> str:
    if m["aspect"] < 0.8:
        return "shorts"
    if m["letterbox"] > 0.1:
        return "cinematic"
    if m["avg_shot"] < 2.2:
        return "viral"
    if m["dissolve_share"] > 0.35:
        return "memories" if m["warmth"] > 0.03 else "cinematic"
    if m["black"] > 0.08 and m["saturation"] < 0.3:
        return "lofi"
    return "vlog"


def learn_style(references: list[str], output: str, base: str | None = None, name: str | None = None) -> str:
    visual, _ = scan_inputs(references)
    vids = [str(p) for p in visual if p.suffix.lower() in VIDEO_EXT]
    if not vids:
        raise ValueError("참고할 영상 파일이 없습니다.")
    metrics = []
    for v in vids:
        log.info("분석 중: %s", Path(v).name)
        try:
            metrics.append(measure_video(v))
        except Exception as exc:
            log.warning("건너뜀 %s: %s", v, exc)
    if not metrics:
        raise ValueError("분석 가능한 영상이 없습니다.")
    keys = ["avg_shot", "cuts_per_min", "dissolve_share", "saturation", "contrast", "warmth", "black", "motion",
            "letterbox", "aspect"]
    avg = {k: float(np.median([m[k] for m in metrics])) for k in keys}
    bpms = [m["bpm"] for m in metrics if m.get("bpm")]
    avg["bpm"] = float(np.median(bpms)) if bpms else None
    base_name = base or _closest_base(avg)
    st = get_style(base_name)
    shot = float(np.clip(avg["avg_shot"], 0.8, 8.0))
    trans = dict(st.transitions)
    total = sum(trans.values())
    dissolve = float(np.clip(avg["dissolve_share"], 0.0, 0.8))
    trans["crossfade"] = int(round(total * dissolve))
    trans["cut"] = int(round(total * (1 - dissolve) * 0.75))
    ref_sat = 0.33  # typical saturation of ungraded phone footage
    style = {
        "avg_shot": round(shot, 2),
        "min_shot": round(max(0.5, shot * 0.45), 2),
        "max_shot": round(shot * 2.2, 2),
        "transitions": trans,
        "grade": {
            "saturation": round(float(np.clip(avg["saturation"] / ref_sat, 0.75, 1.35)), 3),
            "contrast": round(float(np.clip((avg["contrast"] - 0.17) * 2.0, 0.0, 0.3)), 3),
            "warmth": round(float(np.clip(avg["warmth"] * 1.5, -0.1, 0.12)), 3),
            "fade": round(float(np.clip(avg["black"] - 0.02, 0.0, 0.1)), 3),
            "letterbox": 2.39 if avg["letterbox"] > 0.1 else 0.0,
        },
        "punch_in": round(float(np.clip(avg["motion"] * 8, 0.0, 0.6)), 2) if shot < 2.5 else st.punch_in,
    }
    if avg["bpm"]:
        b = avg["bpm"]
        while b > 140:
            b /= 2
        style["bpm"] = [int(b) - 2, int(b) + 2]
    data = {"name": name or Path(output).stem, "base": base_name, "measured": {"videos": metrics, "median": avg},
            "style": style}
    Path(output).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("평균 컷 길이 %.2f초, 분당 컷 %.1f, 디졸브 %.0f%%, 기반 스타일 %s",
             avg["avg_shot"], avg["cuts_per_min"], dissolve * 100, base_name)
    return output
