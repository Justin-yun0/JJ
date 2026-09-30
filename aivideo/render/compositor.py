"""Frame compositor and (parallel) video renderer."""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .. import ffmpeg
from ..styles import Style
from ..timeline import Timeline
from ..utils import ease_out_cubic, log, quiet_opencv
from . import transitions
from .grade import Look, clip_lut
from .fx import TransitionFx
from .overlays import TextLayer
from .sources import make_source


class Renderer:
    def __init__(self, tl: Timeline, style: Style, lang: str = "ko"):
        quiet_opencv()
        self.tl = tl
        self.style = style
        self.W, self.H, self.fps = tl.width, tl.height, tl.fps
        self.clips = sorted(tl.clips, key=lambda c: c.start)
        self.by_id = {c.id: c for c in self.clips}
        self.trans = {(t.a, t.b): t for t in tl.transitions}
        self.look = Look(tl.grade, self.W, self.H, seed=7)
        self.text = TextLayer(tl, style, self.W, self.H, lang)
        self.text.letterbox_bar = self.look.bar
        self.tfx = TransitionFx(tl)
        self.sources: dict[int, object] = {}
        self.luts: dict[int, np.ndarray] = {}
        self.black = np.zeros((self.H, self.W, 3), np.uint8)

    def _source(self, clip):
        src = self.sources.get(clip.id)
        if src is None:
            lut = self.luts.get(clip.id)
            if lut is None:
                lut = clip_lut(clip.grade, self.tl.grade)
                self.luts[clip.id] = lut
            src = make_source(clip, self.W, self.H, self.fps, lut,
                              lambda g: clip_lut(g, self.tl.grade) if g else None)
            self.sources[clip.id] = src
        return src

    def _release(self, t: float):
        for cid in list(self.sources):
            c = self.by_id[cid]
            if c.end < t - 0.05:
                self.sources.pop(cid).close()

    def close(self):
        for s in self.sources.values():
            s.close()
        self.sources.clear()

    def render_frame(self, idx: int) -> np.ndarray:
        t = idx / self.fps
        active = [c for c in self.clips if c.start - 1e-6 <= t < c.end]
        if not active:
            frame = self.black.copy()
        elif len(active) == 1:
            c = active[0]
            frame = self._source(c).frame(t - c.start)
        else:
            active.sort(key=lambda c: c.body_start)
            a, b = active[-2], active[-1]
            tr = self.trans.get((a.id, b.id))
            fa = self._source(a).frame(t - a.start)
            fb = self._source(b).frame(t - b.start)
            if tr is not None:
                p = (t - tr.start) / max(1e-6, tr.duration)
                frame = transitions.apply(tr.kind, fa, fb, p, tr.direction, seed=tr.a * 31 + tr.b)
            else:
                frame = fb
        frame = self._bump(frame, t)
        frame = self.look.apply(frame, idx)
        frame = self.look.bars(frame)
        frame = self.tfx.draw(frame, t)
        frame = self.text.draw(frame, t)
        frame = self._fades(frame, t)
        self._release(t)
        return frame

    def _bump(self, frame, t):
        for b in self.tl.bumps:
            d = t - b
            if 0 <= d < 0.2:
                s = 1 + 0.035 * (1 - ease_out_cubic(d / 0.2))
                M = np.float32([[s, 0, self.W / 2 * (1 - s)], [0, s, self.H / 2 * (1 - s)]])
                return cv2.warpAffine(frame, M, (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return frame

    def _fades(self, frame, t):
        tl = self.tl
        if tl.fade_in > 0 and t < tl.fade_in:
            a = t / tl.fade_in
            frame = cv2.convertScaleAbs(frame, alpha=a, beta=0)
        rem = tl.duration - t
        if tl.fade_out > 0 and rem < tl.fade_out:
            a = max(0.0, rem / tl.fade_out)
            frame = cv2.convertScaleAbs(frame, alpha=a, beta=0)
        return frame


def _render_segment(args):
    tl, style, lang, f0, f1, path, enc, threads, counter = args
    quiet_opencv()
    # every worker gets its share of the cores, not all of them (no thread pile-up across workers)
    cv2.setNumThreads(max(1, threads))
    ffmpeg.DECODE_THREADS = max(2, min(4, threads))
    r = Renderer(tl, style, lang)
    writer = ffmpeg.VideoWriter(path, tl.width, tl.height, tl.fps, enc, threads)
    try:
        for i in range(f0, f1):
            writer.write(r.render_frame(i))
            if counter is not None:
                with counter.get_lock():
                    counter.value += 1
    finally:
        r.close()
        writer.close()
    return path


def _render_single(tl: Timeline, style: Style, out_path: str, enc: dict, lang: str, progress) -> None:
    n = tl.n_frames
    r = Renderer(tl, style, lang)
    writer = ffmpeg.VideoWriter(out_path, tl.width, tl.height, tl.fps, enc)
    try:
        for i in range(n):
            writer.write(r.render_frame(i))
            if progress and i % 5 == 0:
                progress(i / n, f"렌더링 {i}/{n} 프레임")
    finally:
        r.close()
        writer.close()


def chunk_bounds(tl: Timeline, workers: int) -> list[int]:
    """Frame ranges for the render processes.

    More chunks than processes (each ~10-50 s) keep every core busy to the end: a stretch of 4K
    video costs far more than one of photos, so equal thirds would leave cores idle. Boundaries
    snap to hard cuts nearby, so no clip has to be opened twice in the middle."""
    n = tl.n_frames
    fps = tl.fps
    count = int(max(workers, min(workers * 4, round(n / (fps * 10.0)))))
    if count <= 1:
        return [0, n]
    cuts = []
    for c in tl.clips:
        f = int(round(c.start * fps))
        t = f / fps
        if 0 < f < n and sum(1 for o in tl.clips if o.start - 1e-6 <= t < o.end) == 1:
            cuts.append(f)
    cuts = np.array(sorted(set(cuts)), dtype=np.int64)
    bounds = [0]
    for k in range(1, count):
        ideal = int(round(k * n / count))
        if len(cuts):
            near = cuts[np.abs(cuts - ideal) <= fps * 3]
            if len(near):
                ideal = int(near[np.argmin(np.abs(near - ideal))])
        if ideal - bounds[-1] >= fps:
            bounds.append(ideal)
    if n - bounds[-1] < fps and len(bounds) > 1:
        bounds.pop()
    return bounds + [n]


def _render_parallel(tl: Timeline, style: Style, out_path: str, workdir: str, enc: dict, workers: int, lang: str,
                     progress) -> None:
    from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait

    n = tl.n_frames
    cpu = os.cpu_count() or 2
    bounds = chunk_bounds(tl, workers)
    chunks = len(bounds) - 1
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    threads = max(1, cpu // workers)
    parts = [str(Path(workdir) / f"part_{k:03d}.mp4") for k in range(chunks)]
    jobs = [(tl, style, lang, bounds[k], bounds[k + 1], parts[k], enc, threads) for k in range(chunks)]
    try:
        pool = ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker, initargs=(counter,))
        try:
            futs = [pool.submit(_render_segment_shared, j) for j in jobs]
            while True:
                done, pending = wait(futs, timeout=0.5, return_when=FIRST_EXCEPTION)
                if progress:
                    c = counter.value
                    progress(c / n, f"렌더링 {c}/{n} 프레임 ({workers}개 프로세스)")
                failed = [f for f in done if f.exception() is not None]
                if failed:
                    for f in pending:
                        f.cancel()
                    raise failed[0].exception()
                if not pending:
                    break
        except BaseException:
            # cancelled or failed: stop the other workers now instead of waiting for them
            for proc in list(getattr(pool, "_processes", {}).values()):
                try:
                    proc.terminate()
                except Exception:
                    pass
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
        ffmpeg.concat_videos(parts, out_path, workdir)
    finally:
        for p in parts:
            try:
                os.remove(p)
            except OSError:
                pass


def _fit_memory(tl: Timeline, workers: int) -> int:
    """No more render processes than free RAM holds: swapping makes a render 10-20x slower than
    running fewer processes. A worker decoding 4K video needs ~1.3 GB, one with HD/photos ~0.7 GB."""
    from ..utils import available_memory_gb

    free = available_memory_gb()
    if not free or workers <= 1:
        return workers
    big = any(c.kind == "video" and (c.src_size[0] * c.src_size[1] >= 3_500_000) for c in tl.clips)
    per = 1.3 if big else 0.7
    fit = max(1, int((free - 1.0) / per))
    if fit < workers:
        log.warning("메모리 여유 %.1fGB: 렌더링 프로세스를 %d개에서 %d개로 줄입니다", free, workers, fit)
    return max(1, min(workers, fit))


def _run(tl: Timeline, style: Style, out_path: str, workdir: str, enc: dict, workers: int, lang: str,
         progress) -> None:
    from concurrent.futures.process import BrokenProcessPool

    if workers > 1:
        try:
            _render_parallel(tl, style, out_path, workdir, enc, workers, lang, progress)
            return
        except (BrokenProcessPool, OSError, EOFError) as exc:
            # e.g. the host program's __main__ cannot be re-imported by spawned workers (notebooks, stdin)
            log.warning("병렬 렌더링을 사용할 수 없어 단일 프로세스로 렌더링합니다 (%s)", type(exc).__name__)
    _render_single(tl, style, out_path, enc, lang, progress)


def render_video(tl: Timeline, style: Style, out_path: str, workdir: str, enc: dict, workers: int = 0,
                 lang: str = "ko", progress=None) -> str:
    """Render the timeline to a silent H.264 file, in parallel chunks when possible."""
    n = tl.n_frames
    cpu = os.cpu_count() or 2
    if workers <= 0:
        # compositing is the bottleneck with the "veryfast" encoder: one process per core but one,
        # capped to keep memory reasonable (each process holds its own decoders and canvases)
        workers = max(1, min(6, cpu - 1)) if cpu >= 3 else 1
    workers = max(1, min(workers, n // 90 or 1))
    workers = _fit_memory(tl, workers)
    t0 = time.time()
    enc = ffmpeg.pick_encoder(enc, tl.width, tl.height, tl.fps, workers) if "codec" not in enc else enc
    try:
        _run(tl, style, out_path, workdir, enc, workers, lang, progress)
    except ffmpeg.FFmpegError as exc:
        if enc.get("codec", "libx264") == "libx264" or "fallback" not in enc:
            raise
        log.warning("GPU 인코더 오류로 CPU 인코더(x264)로 다시 렌더링합니다: %s", str(exc)[-300:])
        ffmpeg.forget_gpu_encoder(enc, workers)
        enc = enc["fallback"]
        _run(tl, style, out_path, workdir, enc, workers, lang, progress)
    log.info("렌더링 완료: %d 프레임, %.1f초 (%.1f fps, %s)", n, time.time() - t0, n / max(1e-3, time.time() - t0),
             enc.get("codec", "libx264"))
    return out_path


_shared_counter = None


def _init_worker(counter):
    global _shared_counter
    _shared_counter = counter


def _render_segment_shared(args):
    return _render_segment(tuple(args) + (_shared_counter,))
