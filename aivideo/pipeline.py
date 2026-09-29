"""End-to-end pipeline: ingest -> analyse -> transcribe -> AI plan -> music -> edit -> render -> mix."""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import ffmpeg
from .ai import claude, heuristics, transcribe
from .analysis import analyze_items, remove_duplicates
from .audio import synth
from .audio.beats import analyze_music, fit_music
from .audio.composer import GENRES, compose, pick_bpm, sections_from_bars
from .audio.mixer import build_soundtrack
from .config import ASPECTS, Settings
from .director import Director, Plan
from .media import ingest, scan_inputs
from .render.compositor import render_video
from .render.thumbnail import make_thumbnail
from .styles import get_style
from .utils import fmt_srt_time, log, rng_for, setup_logging

STAGES = [  # (key, weight, label)
    ("ingest", 0.02, "파일 불러오는 중"),
    ("analyze", 0.12, "AI 장면 분석 중"),
    ("speech", 0.08, "음성 인식 중"),
    ("plan", 0.05, "AI 연출 계획 중"),
    ("music", 0.07, "AI 음악 작곡 중"),
    ("edit", 0.01, "편집 타임라인 구성 중"),
    ("render", 0.58, "영상 렌더링 중"),
    ("audio", 0.05, "사운드 믹싱 중"),
    ("finish", 0.02, "마무리 중"),
]


class Progress:
    def __init__(self, callback=None):
        self.cb = callback
        self.offsets = {}
        acc = 0.0
        for key, w, _ in STAGES:
            self.offsets[key] = (acc, w)
            acc += w
        self.labels = {k: lab for k, _, lab in STAGES}

    def __call__(self, stage: str, frac: float = 0.0, message: str | None = None):
        start, w = self.offsets.get(stage, (0.0, 0.0))
        total = min(1.0, start + w * max(0.0, min(1.0, frac)))
        msg = message or self.labels.get(stage, stage)
        if self.cb:
            self.cb(total, stage, msg)

    def stage(self, key: str):
        return lambda frac, msg=None: self(key, frac, msg)


@dataclass
class Result:
    video: str
    srt: str | None = None
    thumbnail: str | None = None
    youtube: str | None = None
    project: str | None = None
    duration: float = 0.0
    title: str = ""
    style: str = ""
    plan_source: str = ""
    music: str = ""
    stats: dict = field(default_factory=dict)


class MusicFactory:
    """Provides the beat grid before the edit is fixed, then the final track sized to the edit."""

    def __init__(self, settings: Settings, style, genre: str, rng: np.random.Generator):
        self.settings, self.style, self.genre, self.rng = settings, style, genre, rng
        self.mode = "none" if settings.music == "none" else ("generate" if settings.music in ("auto", "", None) else "file")
        self.analysis = None
        if self.mode == "file":
            self.analysis = analyze_music(settings.music)
            self.tail = 1.2
        else:
            self.tail = 2.4 if self.mode == "generate" else 1.0
        self._bpm = None

    def bpm_hint(self) -> float:
        if self._bpm is None:
            if self.mode == "file":
                self._bpm = float(self.analysis.bpm)
            else:
                self._bpm = pick_bpm(self.genre, self.rng, self.style.bpm if self.genre == self.style.music_genre else None)
        return self._bpm

    def make(self, hook_bars: int, intro_bars: int, body_bars: int, outro_bars: int):
        bpm = self.bpm_hint()
        if self.mode == "none":
            return None
        if self.mode == "generate":
            secs = sections_from_bars(hook_bars, intro_bars, body_bars, outro_bars, bpm)
            music = compose(self.genre, secs, bpm, seed=int(self.rng.integers(1 << 30)))
            synth.clear_caches()
            return music
        bar = 240.0 / bpm
        target = (hook_bars + intro_bars + body_bars + outro_bars) * bar + self.tail
        res = fit_music(self.analysis, target)
        from .audio.beats import sections_from_energy
        res.sections = sections_from_energy(res)
        from .audio.dsp import normalize_loudness
        res.audio = normalize_loudness(res.audio, -14.0, -1.2)
        return res


def _choose_style(settings: Settings, items, plan: Plan | None):
    if settings.style and settings.style != "auto":
        return get_style(settings.style)
    if settings.aspect == "9:16":
        return get_style("shorts")
    if plan and plan.style:
        return get_style(plan.style)
    speech = sum(1 for i in items if i.speech_ratio >= 0.25)
    faces = np.mean([1.0 if i.faces else 0.0 for i in items]) if items else 0
    if speech:
        return get_style("vlog")
    if faces >= 0.55:
        return get_style("memories")
    if faces <= 0.15 and len(items) >= 4:
        return get_style("cinematic")
    return get_style("vlog")


def _write_srt(tl, path: str) -> str | None:
    events = [e for e in tl.texts if e.kind in ("speech", "story", "title", "chapter", "outro", "hook")]
    if not events:
        return None
    with open(path, "w", encoding="utf-8") as fh:
        for k, e in enumerate(events, 1):
            text = e.text if not e.sub else f"{e.text}\n{e.sub}"
            fh.write(f"{k}\n{fmt_srt_time(e.start)} --> {fmt_srt_time(e.end)}\n{text}\n\n")
    return path


def create_video(settings: Settings, progress_cb=None) -> Result:
    setup_logging(settings.verbose, settings.quiet)
    prog = Progress(progress_cb)
    t_start = time.time()
    out_path = Path(settings.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="aivideo_", dir=str(out_path.parent)))
    seed = settings.seed if settings.seed is not None else int(time.time()) % 100000
    rng = rng_for(seed, "director")
    try:
        # 1. ingest ---------------------------------------------------------------
        prog("ingest", 0.0)
        visual, audio_files = scan_inputs(settings.inputs)
        if settings.music == "auto" and audio_files:
            settings.music = str(audio_files[0])
            log.info("입력 폴더의 음악을 사용합니다: %s", audio_files[0].name)
        items = ingest(visual)
        if not items:
            raise ValueError("사진이나 영상 파일을 찾지 못했습니다. (지원: jpg, png, heic, webp, mp4, mov, mkv ...)")
        log.info("미디어 %d개 (사진 %d, 영상 %d)", len(items), sum(i.kind == "image" for i in items),
                 sum(i.kind == "video" for i in items))
        prog("ingest", 1.0)
        # 2. analysis -------------------------------------------------------------
        analyze_items(items, prog.stage("analyze"))
        items = remove_duplicates(items)
        # 3. speech ----------------------------------------------------------------
        if settings.transcribe and settings.captions in ("auto", "speech"):
            if transcribe.backend():
                transcribe.transcribe_items(items, settings.whisper_model,
                                            None if settings.lang == "auto" else settings.lang, prog.stage("speech"))
            elif any(i.kind == "video" and i.has_audio for i in items):
                log.info("음성 자막: faster-whisper 미설치 (pip install faster-whisper) - 스토리 자막만 생성합니다.")
        prog("speech", 1.0)
        # 4. creative plan ---------------------------------------------------------
        prog("plan", 0.1)
        pre_style = get_style(settings.style) if settings.style not in ("auto", "", None) else get_style("vlog")
        heur = heuristics.heuristic_plan(items, pre_style, settings, rng_for(seed, "captions"))
        plan = claude.claude_plan(items, pre_style, settings, heur) or heur
        style = _choose_style(settings, items, plan)
        if plan.source == "heuristic" and style.name != pre_style.name:
            plan = heuristics.heuristic_plan(items, style, settings, rng_for(seed, "captions"))
        if settings.title:
            plan.title = settings.title
        log.info("스타일: %s | 제목: %s | AI: %s", style.label, plan.title,
                 "Claude" if plan.source == "claude" else "오프라인")
        prog("plan", 1.0)
        # 5. output format ----------------------------------------------------------
        aspect = settings.aspect if settings.aspect in ASPECTS else style.default_aspect
        W, H = settings.resolution(aspect)
        # 6. music + edit ------------------------------------------------------------
        prog("music", 0.05)
        genre = settings.music_genre or plan.music_genre or style.music_genre
        if genre not in GENRES:
            genre = style.music_genre
        factory = MusicFactory(settings, style, genre, rng_for(seed, "music"))
        director = Director(items, style, settings, plan, rng, W, H)
        tl, music = director.build(factory)
        prog("music", 1.0, f"음악 준비 완료 ({(music.genre if music else '없음')}, {tl.meta.get('bpm', 0):.0f} BPM)")
        prog("edit", 1.0)
        tl.meta.update({"style": style.name, "aspect": aspect, "seed": seed, "plan_source": plan.source})
        # 7. render -----------------------------------------------------------------
        silent = str(work / "video.mp4")
        render_video(tl, style, silent, str(work), settings.encoder(), settings.workers,
                     "ko" if settings.lang.startswith("ko") else "en", prog.stage("render"))
        # 8. audio -------------------------------------------------------------------
        prog("audio", 0.1)
        wav = str(work / "mix.wav")
        build_soundtrack(tl, music, wav, music_volume=settings.music_volume, duck_db=style.duck_db,
                         original_audio=settings.original_audio, sfx_on=settings.sfx)
        prog("audio", 1.0)
        # 9. mux + extras ---------------------------------------------------------------
        prog("finish", 0.2)
        ffmpeg.mux(silent, wav, str(out_path))
        stem = out_path.with_suffix("")
        res = Result(video=str(out_path), duration=tl.duration, title=plan.title, style=style.name,
                     plan_source=plan.source, music=(music.genre if music else "none"))
        res.srt = _write_srt(tl, str(stem) + ".srt")
        if settings.thumbnail:
            thumb_item = next((i for i in items if i.id == plan.thumbnail_item), None) or max(items, key=lambda i: i.score)
            try:
                from .render.thumbnail import THUMB_SIZES

                res.thumbnail = make_thumbnail(thumb_item, plan.thumbnail_text or plan.title, style,
                                               str(stem) + "_thumbnail.jpg", size=THUMB_SIZES.get(aspect, (1280, 720)))
            except Exception as exc:
                log.warning("썸네일 생성 실패: %s", exc)
        lang = "ko" if settings.lang.startswith("ko") else "en"
        yt_path = str(stem) + "_youtube.txt"
        Path(yt_path).write_text(heuristics.youtube_text(plan, tl, lang), encoding="utf-8")
        res.youtube = yt_path
        proj = str(stem) + "_project.json"
        Path(proj).write_text(tl.to_json(), encoding="utf-8")
        res.project = proj
        res.stats = {"seconds": round(time.time() - t_start, 1), "clips": len(tl.clips),
                     "transitions": len(tl.transitions), "captions": len(tl.texts), "bpm": tl.meta.get("bpm"),
                     "resolution": f"{W}x{H}"}
        prog("finish", 1.0, "완료!")
        log.info("완성: %s (%.1f초, 작업 %.0f초)", out_path, tl.duration, time.time() - t_start)
        return res
    finally:
        if not settings.keep_temp:
            shutil.rmtree(work, ignore_errors=True)
        else:
            log.info("임시 파일 보관: %s", work)
