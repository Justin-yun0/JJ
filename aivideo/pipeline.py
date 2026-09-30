"""End-to-end pipeline: ingest -> analyse -> transcribe -> AI plan -> music -> edit -> render -> mix."""
from __future__ import annotations

import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import ffmpeg
from .ai import claude, heuristics, transcribe
from .analysis import analyze_items, remove_duplicates
from .audio.beats import analyze_music, fit_music
from .audio.composer import GENRES, pick_bpm
from .audio.mixer import build_soundtrack
from .config import ASPECTS, Settings
from .director import Director, Plan
from .media import ingest, scan_inputs
from .render.compositor import render_video
from .styles import customize, get_style
from .utils import fmt_srt_time, log, rng_for, setup_logging

STAGES = [  # (key, weight, label)
    ("ingest", 0.02, "파일 불러오는 중"),
    ("analyze", 0.11, "AI 장면 분석 중"),
    ("speech", 0.07, "음성 인식 중"),
    ("youtube", 0.03, "유튜브 인기 영상 학습 중"),
    ("plan", 0.04, "AI 연출 계획 중"),
    ("music", 0.08, "AI 음악 작곡 중"),
    ("edit", 0.01, "편집 타임라인 구성 중"),
    ("render", 0.57, "영상 렌더링 중"),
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
        self.spent: dict[str, float] = {}
        self._cur, self._t = None, time.time()

    def __call__(self, stage: str, frac: float = 0.0, message: str | None = None):
        now = time.time()
        if stage != self._cur:
            if self._cur:
                self.spent[self._cur] = self.spent.get(self._cur, 0.0) + now - self._t
            self._cur, self._t = stage, now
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
    thumbnails: list = field(default_factory=list)
    youtube: str | None = None
    project: str | None = None
    duration: float = 0.0
    title: str = ""
    style: str = ""
    plan_source: str = ""
    music: str = ""
    stats: dict = field(default_factory=dict)
    package: dict = field(default_factory=dict)       # YouTube titles / description / tags
    request: dict = field(default_factory=dict)       # what was understood from the request
    learned: list = field(default_factory=list)       # YouTube trend summary lines
    notes: list = field(default_factory=list)         # editing notes (chapters, shortfalls, ...)
    chapters: list = field(default_factory=list)
    captions: list = field(default_factory=list)       # editable texts: key, kind, start, end, text


class MusicFactory:
    """Music for the director: the beat grid while the edit is planned, then the final track(s).

    ``song_plan(n)`` decides genre + tempo for each of ``n`` songs (long videos change songs per
    chapter block, drawn from the style's genre palette); ``render(specs)`` composes them in
    parallel and joins them into one soundtrack with one continuous beat grid.
    """

    def __init__(self, settings: Settings, style, genre: str, rng: np.random.Generator):
        self.settings, self.style, self.genre, self.rng = settings, style, genre, rng
        self.mode = "none" if settings.music == "none" else ("generate" if settings.music in ("auto", "", None) else "file")
        self.analysis = None
        if self.mode == "file":
            self.analysis = analyze_music(settings.music)
            self.tail = 1.2
        else:
            self.tail = 2.4 if self.mode == "generate" else 1.0
        palette = [genre]
        if not settings.music_genre:
            palette += [g for g in (style.genres or ()) if g in GENRES and g != genre]
        self.palette = palette
        self._bpm = None
        self._plan: list = []

    def _bpm_for(self, genre: str) -> float:
        rng_range = self.style.bpm if genre == self.style.music_genre else None
        return pick_bpm(genre, self.rng, rng_range)

    def bpm_hint(self) -> float:
        if self._bpm is None:
            self._bpm = float(self.analysis.bpm) if self.mode == "file" else self._bpm_for(self.genre)
        return self._bpm

    def song_plan(self, n: int) -> list[tuple[str, float]]:
        first = (self.genre if self.mode != "file" else "file", self.bpm_hint())
        plan = [first]
        for k in range(1, n):
            g = self.palette[k % len(self.palette)] if self.mode == "generate" else first[0]
            bpm = self._bpm_for(g) if self.mode == "generate" else first[1]
            plan.append((g, bpm))
        self._plan = plan
        return plan

    def render(self, specs: list[dict]):
        """Returns (grid source, audio music or None)."""
        from .audio.playlist import SongSpec, compose_songs, grid_only, join_songs

        songs = [SongSpec(genre=sp["genre"] if sp["genre"] in GENRES else self.genre, bpm=float(sp["bpm"]),
                          hook=int(sp["hook"]), intro=int(sp["intro"]), body=int(sp["body"]), outro=int(sp["outro"]),
                          seed=int(self.rng.integers(1 << 30))) for sp in specs]
        if self.mode == "none":
            return grid_only(songs, self.tail), None
        if self.mode == "generate":
            results = compose_songs(songs, self.settings.workers)
            music = results[0] if len(results) == 1 else join_songs(songs, results, self.tail)
            return music, music
        bpm = self.bpm_hint()
        target = sum(sp.bars for sp in songs) * 240.0 / bpm + self.tail
        res = fit_music(self.analysis, target)
        from .audio.beats import sections_from_energy
        from .audio.dsp import normalize_loudness

        res.sections = sections_from_energy(res)
        res.audio = normalize_loudness(res.audio, -14.0, -1.2)
        return res, res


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


def _mmss(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60}분 {sec % 60}초" if sec >= 60 else f"{sec}초"


def _write_srt(tl, path: str) -> str | None:
    events = [e for e in tl.texts if e.kind in ("speech", "story", "title", "chapter", "outro", "hook")]
    if not events:
        return None
    with open(path, "w", encoding="utf-8") as fh:
        for k, e in enumerate(events, 1):
            text = e.text if not e.sub else f"{e.text}\n{e.sub}"
            fh.write(f"{k}\n{fmt_srt_time(e.start)} --> {fmt_srt_time(e.end)}\n{text}\n\n")
    return path


def _learn_youtube(settings: Settings, topic: str, lang: str, progress):
    """Top-video trend profile for the topic (cached for days; quota-friendly). None when unavailable."""
    from .userconfig import get_key

    key = get_key("YOUTUBE_API_KEY")
    if not settings.youtube or not key:
        return None
    from .styles import STYLE_NAMES
    from .youtube.profile import YouTubeError, cached_profile, default_query, learn

    style_hint = settings.style if settings.style in STYLE_NAMES else ""
    try:
        return learn(topic, key, lang, style_hint, progress=progress)
    except YouTubeError as exc:
        log.warning("유튜브 학습: %s", exc)
        return cached_profile(default_query(topic, style_hint, lang), lang, max_age_days=60)
    except Exception as exc:  # never let learning break a render
        log.warning("유튜브 학습을 건너뜁니다: %s", exc)
        return None


def create_video(settings: Settings, progress_cb=None) -> Result:
    setup_logging(settings.verbose, settings.quiet)
    prog = Progress(progress_cb)
    t_start = time.time()
    out_path = Path(settings.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="aivideo_", dir=str(out_path.parent)))
    seed = settings.seed if settings.seed is not None else int(time.time()) % 100000
    rng = rng_for(seed, "director")
    lang = "ko" if settings.lang.startswith("ko") else "en"
    try:
        # 0. the creator's request ----------------------------------------------------
        interp = None
        if (settings.request or "").strip():
            from .ai import request as request_mod

            interp = request_mod.interpret(settings.request, lang, settings.use_llm, settings.llm_model)
            request_mod.apply_request(settings, interp, set(getattr(settings, "_explicit", ()) or ()))
            lang = "ko" if settings.lang.startswith("ko") else "en"
            if interp.notes:
                log.info("요청사항 반영: %s", " / ".join(interp.notes))
        if settings.intro_style == "none":
            settings.intro = False
        # 1. ingest ---------------------------------------------------------------
        prog("ingest", 0.0)
        visual, audio_files = scan_inputs(settings.inputs)
        if settings.music == "auto" and audio_files and settings.folder_music:
            settings.music = str(audio_files[0])
            log.info("입력 폴더의 음악을 사용합니다: %s", audio_files[0].name)
        items = ingest(visual)
        if settings.date:
            from .media import shift_dates

            moved = shift_dates(items, settings.date)
            log.info("촬영 날짜를 %s부터로 맞췄습니다 (%+d일)", settings.date, moved)
        if not items:
            raise ValueError("사진이나 영상 파일을 찾지 못했습니다. (지원: jpg, png, heic, webp, mp4, mov, mkv ...)")
        log.info("미디어 %d개 (사진 %d, 영상 %d)", len(items), sum(i.kind == "image" for i in items),
                 sum(i.kind == "video" for i in items))
        prog("ingest", 1.0)
        # 2. analysis -------------------------------------------------------------
        analyze_items(items, prog.stage("analyze"))
        items = remove_duplicates(items)
        # 3. speech ----------------------------------------------------------------
        speech_note = ""
        if settings.transcribe and settings.captions in ("auto", "speech"):
            has_voice_media = any(i.kind == "video" and i.has_audio for i in items)
            try:
                if transcribe.backend():
                    transcribe.transcribe_items(items, settings.whisper_model,
                                                None if settings.lang == "auto" else settings.lang,
                                                prog.stage("speech"))
                elif has_voice_media:
                    speech_note = transcribe.backend_error() or ""
                    log.info("음성 자막: faster-whisper를 쓸 수 없어 스토리 자막만 만듭니다.")
            except Exception as exc:  # speech captions are optional: never lose the video over them
                log.warning("음성 인식을 건너뜁니다: %s", exc)
                speech_note = f"음성 인식을 건너뛰었습니다: {exc}"
                for i in items:
                    i.speech, i.speech_ratio = [], 0.0
            if speech_note and has_voice_media:
                speech_note = "음성 자막 없이 만들었습니다 - " + speech_note
        prog("speech", 1.0)
        # 4. learn from top YouTube videos -------------------------------------------
        topic = (settings.youtube_topic or (interp.topic if interp else "")).strip()
        profile = _learn_youtube(settings, topic, lang, prog.stage("youtube"))
        learned = profile.summary() if profile else []
        settings._learned = learned + ([f"예시 제목: {t}" for t in profile.titles.get("samples", [])[:5]]
                                       if profile else [])
        prog("youtube", 1.0)
        # 5. creative plan ---------------------------------------------------------
        prog("plan", 0.1)
        pre_style = customize(get_style(settings.style) if settings.style not in ("auto", "", None) else get_style("vlog"),
                              settings)
        heur = heuristics.heuristic_plan(items, pre_style, settings, rng_for(seed, "captions"), topic)
        plan = claude.claude_plan(items, pre_style, settings, heur) or heur
        style = customize(_choose_style(settings, items, plan), settings)
        if plan.source == "heuristic" and style.name != pre_style.name:
            plan = heuristics.heuristic_plan(items, style, settings, rng_for(seed, "captions"), topic)
        if settings.title:
            plan.title = settings.title
        if profile is not None and settings.look in ("auto", "", None):
            for k, v in profile.grade_bias().items():
                if k == "saturation":
                    style.grade.saturation *= 1 + v
                else:
                    setattr(style.grade, k, getattr(style.grade, k) + v)
        log.info("스타일: %s | 제목: %s | AI: %s", style.label, plan.title,
                 "Claude" if plan.source == "claude" else "오프라인")
        prog("plan", 1.0)
        # 6. output format ----------------------------------------------------------
        aspect = settings.aspect if settings.aspect in ASPECTS else style.default_aspect
        W, H = settings.resolution(aspect)
        # 7. music + edit ------------------------------------------------------------
        prog("music", 0.05)
        genre = settings.music_genre or plan.music_genre or style.music_genre
        if genre not in GENRES:
            genre = style.music_genre
        factory = MusicFactory(settings, style, genre, rng_for(seed, "music"))
        director = Director(items, style, settings, plan, rng, W, H, profile.hints() if profile else None)
        tl, music = director.build(factory)
        songs = tl.meta.get("songs") or []
        from .render.fx import plan_fx

        tl.meta.setdefault("notes", []).extend(plan_fx(tl, items, style.name, settings,
                                                        profile.hints() if profile else None, seed))
        if profile is not None and profile.titles.get("emoji_share") is not None:
            learned.append(f"제목 이모지 사용 {profile.titles['emoji_share']:.0%}" +
                           (f" ({''.join(profile.titles.get('emojis', [])[:5])})" if profile.titles.get('emojis') else "")
                           + " → 영상 스티커 양에 반영")
        from .render.fx import apply_caption_edits, vary_captions

        vary_captions(tl, style.name, settings, seed)
        if settings.caption_edits:
            n_ed = apply_caption_edits(tl, settings.caption_edits)
            tl.meta.setdefault("notes", []).append(f"직접 고친 자막 {n_ed}개 반영")
        prog("music", 1.0, f"음악 준비 완료 ({(music.genre if music else '없음')}, {len(songs) or 1}곡)")
        prog("edit", 1.0)
        tl.meta.update({"style": style.name, "aspect": aspect, "seed": seed, "plan_source": plan.source})
        # 8. render -----------------------------------------------------------------
        prog("render", 0.0, "영상 렌더링 준비 중 (GPU 디코딩 확인)")
        ffmpeg.prepare_hw_decode(sorted({c.path for c in tl.clips if c.kind == "video"}))
        silent = str(work / "video.mp4")
        render_video(tl, style, silent, str(work), settings.encoder(), settings.workers, lang, prog.stage("render"))
        # 9. audio -------------------------------------------------------------------
        prog("audio", 0.1)
        wav = str(work / "mix.wav")
        build_soundtrack(tl, music, wav, music_volume=settings.music_volume, duck_db=style.duck_db,
                         original_audio=settings.original_audio, sfx_on=settings.sfx)
        prog("audio", 1.0)
        # 10. mux + extras --------------------------------------------------------------
        prog("finish", 0.2)
        ffmpeg.mux(silent, wav, str(out_path))
        stem = out_path.with_suffix("")
        res = Result(video=str(out_path), duration=tl.duration, title=plan.title, style=style.name,
                     plan_source=plan.source, music=(music.genre if music else "none"), learned=learned,
                     notes=list(tl.meta.get("notes", [])) + ([speech_note] if speech_note else []),
                     chapters=list(tl.chapters))
        if interp is not None:
            res.request = interp.to_dict()
        res.captions = [{"key": f"{e.kind}:{e.start:.2f}", "kind": e.kind, "start": round(e.start, 2),
                         "end": round(e.end, 2), "text": e.text} for e in sorted(tl.texts, key=lambda e: e.start)
                        if e.kind in ("title", "hook", "chapter", "story", "speech", "outro") and e.text]
        res.srt = _write_srt(tl, str(stem) + ".srt")
        if settings.thumbnail:
            thumb_item = next((i for i in items if i.id == plan.thumbnail_item), None) or max(items, key=lambda i: i.score)
            try:
                from .render.thumbnail import THUMB_SIZES, make_thumbnails

                band = (profile.thumbs or {}).get("text_band") if profile else None
                res.thumbnails = make_thumbnails(items, thumb_item, plan.thumbnail_text or plan.title, style, str(stem),
                                                 size=THUMB_SIZES.get(aspect, (1280, 720)), text_band=band)
                res.thumbnail = res.thumbnails[0] if res.thumbnails else None
            except Exception as exc:
                log.warning("썸네일 생성 실패: %s", exc)
        from .youtube.package import build_package, package_text

        if music is None:
            music_desc = ""
        elif factory.mode == "generate":
            music_desc = ("🎵 음악: JJ AI 영상 스튜디오가 직접 작곡한 오리지널 곡 (저작권 걱정 없음)" if lang == "ko"
                          else "🎵 Music: original tracks composed by JJ AI Video Studio")
        else:
            music_desc = f"🎵 음악: {Path(settings.music).stem}" if lang == "ko" else f"🎵 Music: {Path(settings.music).stem}"
        res.package = build_package(plan, tl, style, topic, profile, lang, music_desc)
        yt_path = str(stem) + "_youtube.txt"
        Path(yt_path).write_text(package_text(res.package, lang, learned), encoding="utf-8")
        res.youtube = yt_path
        proj = str(stem) + "_project.json"
        Path(proj).write_text(tl.to_json(), encoding="utf-8")
        res.project = proj
        prog("finish", 0.9)
        spent = {k: round(v, 1) for k, v in prog.spent.items() if v >= 0.05}
        names = {"analyze": "분석", "speech": "음성 인식", "youtube": "유튜브 학습", "music": "작곡", "render": "렌더링",
                 "audio": "사운드", "ingest": "불러오기"}
        top = sorted(((v, k) for k, v in spent.items() if k in names and v >= 1), reverse=True)[:4]
        if top:
            fps = tl.n_frames / max(0.1, spent.get("render", 0.1))
            res.notes.append("제작 시간: " + " · ".join(f"{names[k]} {_mmss(v)}" for v, k in top) +
                             f" (렌더링 {fps:.0f}fps)")
        res.stats = {"seconds": round(time.time() - t_start, 1), "stages": spent, "seed": seed, "clips": len(tl.clips),
                     "transitions": len(tl.transitions), "captions": len(tl.texts), "bpm": tl.meta.get("bpm"),
                     "songs": len(songs), "chapters": len(tl.chapters), "resolution": f"{W}x{H}"}
        prog("finish", 1.0, "완료!")
        log.info("완성: %s (%.1f초, 작업 %.0f초)", out_path, tl.duration, time.time() - t_start)
        return res
    finally:
        if not settings.keep_temp:
            shutil.rmtree(work, ignore_errors=True)
        else:
            log.info("임시 파일 보관: %s", work)
