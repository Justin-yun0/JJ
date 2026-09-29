"""Local web studio: drop photos/videos, describe the video in your own words, learn from top YouTube
videos, pick from every option, watch progress, preview, download, and remake with changes.

Runs on 127.0.0.1 for one person. Photos and videos never leave the computer (Claude, when a key is
set, receives only small thumbnails; the YouTube API is only asked about public videos).
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

from .. import __version__
from ..config import ASPECTS, QUALITY, Settings
from ..media import AUDIO_EXT, IMAGE_EXT, VIDEO_EXT
from ..styles import (CAPTION_PRESETS, CHAPTER_MODES, CHAPTER_STYLES, INTRO_STYLES, LOOKS, MAX_DURATION, OUTRO_STYLES,
                      STYLE_NAMES, TRANSITION_SETS, options_catalog)
from ..userconfig import get_key, load_env, mask, set_key
from ..utils import ROOT_DIR, log, setup_logging

WEB_DIR = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("AIVIDEO_WORKSPACE", ROOT_DIR / "workspace"))
GENRES = {"edm", "pop", "acoustic", "cinematic", "piano", "lofi"}
CHOICES = {
    "style": {"auto", *STYLE_NAMES}, "aspect": {"auto", *ASPECTS}, "quality": set(QUALITY),
    "music_genre": {"auto", *GENRES}, "captions": {"auto", "speech", "story", "off"},
    "order": {"auto", "time", "name", "shuffle"}, "lang": {"ko", "en"}, "intro_style": {"auto", "none", *INTRO_STYLES},
    "hook": {"auto", "on", "off"}, "chapters": set(CHAPTER_MODES), "chapter_style": {"auto", *CHAPTER_STYLES},
    "transition_style": {"auto", *TRANSITION_SETS}, "caption_style": {"auto", *CAPTION_PRESETS},
    "look": {"auto", *LOOKS}, "focus": {"auto", "people", "scenery"}, "outro_style": {"auto", *OUTRO_STYLES},
    "music_change": {"auto", "single", "chapter"},
}
NUMS = {"duration": (5.0, MAX_DURATION), "pace": (0.6, 1.6), "caption_size": (0.6, 1.6), "music_volume": (0.0, 2.0),
        "original_audio": (0.0, 1.5), "endscreen": (0.0, 20.0)}
TRISTATE = ("letterbox", "grain", "date_stamp", "collage", "timelapse", "slow_motion")
BOOLS = ("intro", "outro", "sfx", "youtube", "thumbnail")
TEXTS = {"title": 40, "subtitle": 40, "outro_text": 40, "request": 2000, "youtube_topic": 40}
OUTPUT_KINDS = ("video", "srt", "youtube", "thumbnail", "thumbnail_2", "thumbnail_3")


class Cancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    folder: Path
    settings: Settings
    options: dict = field(default_factory=dict)
    media_dir: Path | None = None
    status: str = "queued"          # queued | running | done | error | cancelled
    progress: float = 0.0
    stage: str = ""
    message: str = "대기 중"
    error: str = ""
    created: float = field(default_factory=time.time)
    started: float = 0.0
    finished: float = 0.0
    result: dict = field(default_factory=dict)
    cancel: bool = False
    n_files: int = 0

    def public(self) -> dict:
        elapsed = (self.finished or time.time()) - self.started if self.started else 0.0
        eta = None
        if self.status == "running" and self.progress > 0.08:
            eta = elapsed * (1 - self.progress) / self.progress
        return {"id": self.id, "status": self.status, "progress": round(self.progress, 4), "stage": self.stage,
                "message": self.message, "error": self.error, "elapsed": round(elapsed, 1),
                "eta": None if eta is None else round(eta), "result": self.result, "options": self.options,
                "title": self.result.get("title", ""), "created": self.created, "n_files": self.n_files}


class JobManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.q: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, job: Job):
        with self.lock:
            self.jobs[job.id] = job
        self.q.put(job.id)

    def _worker(self):
        from ..pipeline import create_video

        while True:
            jid = self.q.get()
            job = self.jobs.get(jid)
            if job is None or job.cancel:
                if job:
                    job.status = "cancelled"
                continue
            job.status, job.started = "running", time.time()

            def cb(p, stage, msg, job=job):
                if job.cancel:
                    raise Cancelled()
                job.progress, job.stage, job.message = p, stage, msg

            try:
                res = create_video(job.settings, cb)
                out = job.folder / "output"
                files = {}
                for k, v in (("video", res.video), ("srt", res.srt), ("youtube", res.youtube)):
                    if v and Path(v).exists() and Path(v).parent == out:
                        files[k] = Path(v).name
                for n, t in enumerate(res.thumbnails or [], 1):
                    if t and Path(t).exists() and Path(t).parent == out:
                        files["thumbnail" if n == 1 else f"thumbnail_{n}"] = Path(t).name
                job.result = {
                    "title": res.title, "style": res.style, "duration": round(res.duration, 1), "music": res.music,
                    "ai": res.plan_source, "stats": res.stats, "files": files, "package": res.package,
                    "request": res.request, "learned": res.learned, "notes": res.notes, "chapters": res.chapters,
                }
                if res.youtube and Path(res.youtube).exists():
                    job.result["youtube_text"] = Path(res.youtube).read_text(encoding="utf-8")
                job.status, job.progress, job.message = "done", 1.0, "완료!"
            except Cancelled:
                job.status, job.message = "cancelled", "취소되었습니다"
            except Exception as exc:  # report, keep the app alive
                log.error("작업 실패: %s\n%s", exc, traceback.format_exc())
                job.status, job.error, job.message = "error", str(exc), "오류가 발생했습니다"
            finally:
                job.finished = time.time()


def _safe_name(name: str) -> str:
    name = Path(name).name
    name = re.sub(r"[^\w\-.가-힣 ()]+", "_", name).strip(" .") or "file"
    return name[:120]


def _safe_dir(part: str) -> str:
    part = re.sub(r"[^\w\-가-힣 ()]+", "_", part).strip(" ._")
    return part[:60]


def clean_options(raw: dict) -> dict:
    """Validate everything coming from the browser; unknown values fall back to 'auto'."""
    out = {}
    for k, allowed in CHOICES.items():
        v = str(raw.get(k, "auto") or "auto")
        out[k] = v if v in allowed else ("auto" if "auto" in allowed else next(iter(allowed)))
    if out["quality"] not in QUALITY:
        out["quality"] = "standard"
    for k, (lo, hi) in NUMS.items():
        v = raw.get(k)
        try:
            out[k] = None if v in (None, "", "auto") else float(min(hi, max(lo, float(v))))
        except (TypeError, ValueError):
            out[k] = None
    for k in TRISTATE:
        v = raw.get(k, "auto")
        out[k] = True if v in (True, "on", "1", 1) else False if v in (False, "off", "0", 0) else None
    for k in BOOLS:
        v = raw.get(k, True)
        out[k] = not (v in (False, "0", 0, "off", "false"))
    for k, n in TEXTS.items():
        v = str(raw.get(k) or "").strip()
        out[k] = v[:n]
    names = raw.get("chapter_names") or []
    if isinstance(names, str):
        names = [x for x in re.split(r"[,\n]", names)]
    out["chapter_names"] = [str(x).strip()[:20] for x in names if str(x).strip()][:12]
    music = str(raw.get("music", "auto"))
    out["music"] = music if music in ("auto", "file", "none") else "auto"
    return out


def settings_from(opts: dict, inputs: list[str], output: str, music_file: str | None) -> Settings:
    music = "none" if opts["music"] == "none" else (music_file if (opts["music"] == "file" and music_file) else "auto")
    s = Settings(
        inputs=inputs, output=output, style=opts["style"], aspect=opts["aspect"], quality=opts["quality"],
        duration=opts["duration"], title=opts["title"] or None, subtitle=opts["subtitle"] or None,
        outro_text=opts["outro_text"] or None, music=music,
        music_genre=None if opts["music_genre"] == "auto" else opts["music_genre"],
        music_volume=opts["music_volume"] if opts["music_volume"] is not None else 1.0,
        original_audio=opts["original_audio"], captions=opts["captions"], intro=opts["intro"],
        outro=opts["outro"], sfx=opts["sfx"], thumbnail=opts["thumbnail"], order=opts["order"], lang=opts["lang"],
        request=opts["request"], youtube=opts["youtube"], youtube_topic=opts["youtube_topic"],
        intro_style=opts["intro_style"], hook=opts["hook"], chapters=opts["chapters"],
        chapter_style=opts["chapter_style"], chapter_names=opts["chapter_names"],
        transition_style=opts["transition_style"], caption_style=opts["caption_style"],
        caption_size=opts["caption_size"] or 1.0, look=opts["look"], pace=opts["pace"] or 1.0, focus=opts["focus"],
        outro_style=opts["outro_style"], endscreen=opts["endscreen"] or 0.0, music_change=opts["music_change"],
        letterbox=opts["letterbox"], grain=opts["grain"], date_stamp=opts["date_stamp"], collage=opts["collage"],
        timelapse=opts["timelapse"], slow_motion=opts["slow_motion"], quiet=True,
    )
    if s.style == "auto" and s.aspect == "9:16" and not s.request:
        s.style = "shorts"
    # fields the user set on purpose win over what the request text says
    defaults = Settings()
    s._explicit = {k for k in ("style", "aspect", "quality", "duration", "title", "subtitle", "outro_text",
                               "music_genre", "captions", "order", "intro_style", "hook", "chapters", "chapter_style",
                               "transition_style", "caption_style", "caption_size", "look", "pace", "focus",
                               "outro_style", "endscreen", "music_change", *TRISTATE)
                   if getattr(s, k) != getattr(defaults, k)}
    if music == "none":
        s._explicit.add("music")
    return s


def _require_local_request():
    # state-changing calls must come from our own page (blocks cross-site form posts to localhost)
    if request.headers.get("X-Requested-With") != "aivideo":
        abort(400)


def create_app() -> Flask:
    load_env()
    app = Flask(__name__, static_folder=str(WEB_DIR / "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 ** 3
    manager = JobManager()
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    app.extensions["aivideo"] = {"manager": manager}

    @app.after_request
    def headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        return resp

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR / "templates", "index.html")

    @app.get("/favicon.ico")
    def favicon():
        return send_from_directory(WEB_DIR / "static", "favicon.svg", mimetype="image/svg+xml")

    def _status() -> dict:
        from ..ai import claude, transcribe
        from ..youtube.api import quota_used

        yt = get_key("YOUTUBE_API_KEY")
        return {
            "version": __version__, "claude": claude.available(), "whisper": transcribe.backend() or "",
            "whisper_error": transcribe.backend_error(),
            "youtube": {"key": bool(yt), "masked": mask(yt) if yt else "", "quota_used": quota_used()},
            "anthropic_key": mask(get_key("ANTHROPIC_API_KEY")) if get_key("ANTHROPIC_API_KEY") else "",
        }

    @app.get("/api/info")
    def info():
        data = _status()
        data["options"] = options_catalog()
        data["accept"] = sorted(IMAGE_EXT | VIDEO_EXT | AUDIO_EXT)
        data["workspace"] = str(WORKSPACE)
        return jsonify(data)

    @app.post("/api/settings")
    def save_settings():
        _require_local_request()
        body = request.get_json(silent=True) or {}
        msg = []
        for field_name, env in (("youtube_key", "YOUTUBE_API_KEY"), ("anthropic_key", "ANTHROPIC_API_KEY")):
            if field_name in body:
                val = str(body[field_name] or "").strip()
                if val and not re.fullmatch(r"[A-Za-z0-9_\-.]{16,200}", val):
                    return jsonify({"error": "키 형식이 올바르지 않습니다."}), 400
                set_key(env, val)
        if get_key("YOUTUBE_API_KEY") and body.get("youtube_key"):
            from ..youtube.api import YouTubeAPI

            ok, m = YouTubeAPI(get_key("YOUTUBE_API_KEY")).check()
            msg.append(("유튜브: " + m) if ok else ("유튜브 키 확인 실패: " + m))
        data = _status()
        data["message"] = " / ".join(msg) or "저장했습니다."
        return jsonify(data)

    @app.post("/api/interpret")
    def interpret():
        _require_local_request()
        from ..ai.request import parse_request

        body = request.get_json(silent=True) or {}
        it = parse_request(str(body.get("request", ""))[:2000], str(body.get("lang", "ko")))
        return jsonify(it.to_dict())

    @app.post("/api/youtube/learn")
    def youtube_learn():
        _require_local_request()
        from ..youtube.profile import YouTubeError, learn

        body = request.get_json(silent=True) or {}
        key = get_key("YOUTUBE_API_KEY")
        if not key:
            return jsonify({"error": "유튜브 API 키가 없습니다. 오른쪽 위 [설정]에서 키를 넣어 주세요."}), 400
        style = str(body.get("style") or "")
        try:
            prof = learn(str(body.get("topic") or "")[:40], key, str(body.get("lang", "ko")),
                         style if style in STYLE_NAMES else "", use_cache=not body.get("refresh"))
        except YouTubeError as exc:
            return jsonify({"error": str(exc), "reason": exc.reason}), 400
        except Exception as exc:
            log.warning("youtube learn failed: %s", exc)
            return jsonify({"error": f"유튜브 분석 중 오류: {exc}"}), 500
        data = prof.to_dict()
        data["quota_used"] = __import__("aivideo.youtube.api", fromlist=["quota_used"]).quota_used()
        return jsonify(data)

    @app.get("/api/preview/<kind>/<name>.jpg")
    def preview(kind, name):
        from .preview import render_preview

        aspect = request.args.get("aspect", "16:9")
        style = request.args.get("style", "vlog")
        data = render_preview(kind, name, aspect if aspect in ASPECTS else "16:9",
                              style if style in STYLE_NAMES else "vlog")
        if data is None:
            abort(404)
        return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    @app.post("/api/jobs")
    def create_job():
        _require_local_request()
        files = request.files.getlist("files")
        if not files:
            return jsonify({"error": "사진이나 영상을 올려주세요."}), 400
        try:
            opts = clean_options(json.loads(request.form.get("options") or "{}"))
            paths = json.loads(request.form.get("paths") or "[]")
            mtimes = json.loads(request.form.get("mtimes") or "[]")
        except (ValueError, TypeError):
            return jsonify({"error": "잘못된 요청입니다."}), 400
        jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        folder = WORKSPACE / "jobs" / jid
        media_dir = folder / "media"
        out_dir = folder / "output"
        media_dir.mkdir(parents=True)
        out_dir.mkdir(parents=True)
        # folder uploads keep their sub-folders (chapter names); a shared top folder becomes the input root
        rels = []
        for k, f in enumerate(files):
            rel = str(paths[k]) if k < len(paths) and paths[k] else (f.filename or f"file{k}")
            parts = [p for p in re.split(r"[\\/]+", rel) if p and p not in (".", "..")]
            rels.append(parts or [f"file{k}"])
        tops = {p[0] for p in rels if len(p) > 1}
        common = next(iter(tops)) if len(tops) == 1 and all(len(p) > 1 for p in rels) else None
        root = media_dir / _safe_dir(common) if common and _safe_dir(common) else media_dir
        n_visual, music_path = 0, None
        for k, (f, parts) in enumerate(zip(files, rels)):
            name = _safe_name(parts[-1])
            ext = Path(name).suffix.lower()
            if ext in AUDIO_EXT:
                music_path = folder / ("music" + ext)
                f.save(music_path)
                continue
            if ext not in IMAGE_EXT and ext not in VIDEO_EXT:
                continue
            subdirs = [_safe_dir(x) for x in (parts[1:-1] if common else parts[:-1])][:2]
            dest_dir = root.joinpath(*[d for d in subdirs if d])
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / name
            if dest.exists():
                dest = dest_dir / f"{Path(name).stem}_{k}{ext}"
            f.save(dest)
            n_visual += 1
            if k < len(mtimes):
                try:
                    ts = float(mtimes[k]) / 1000.0
                    if 946684800 < ts < time.time() + 86400:
                        os.utime(dest, (ts, ts))
                except (TypeError, ValueError, OSError):
                    pass
        if n_visual == 0:
            shutil.rmtree(folder, ignore_errors=True)
            return jsonify({"error": "지원되는 사진/영상 파일이 없습니다."}), 400
        s = settings_from(opts, [str(root)], str(out_dir / "AI_편집_영상.mp4"), str(music_path) if music_path else None)
        job = Job(jid, folder, s, options=opts, media_dir=root, n_files=n_visual)
        manager.submit(job)
        return jsonify({"id": jid})

    @app.post("/api/jobs/<jid>/remix")
    def remix(jid):
        _require_local_request()
        old = manager.jobs.get(jid)
        if not old or not old.media_dir or not old.media_dir.exists():
            return jsonify({"error": "원본 파일이 없어 다시 만들 수 없습니다. 새로 올려 주세요."}), 410
        opts = clean_options(request.get_json(silent=True) or {})
        nid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        folder = WORKSPACE / "jobs" / nid
        (folder / "output").mkdir(parents=True)
        music_file = next((str(p) for p in old.folder.glob("music.*")), None)
        s = settings_from(opts, [str(old.media_dir)], str(folder / "output" / "AI_편집_영상.mp4"), music_file)
        job = Job(nid, folder, s, options=opts, media_dir=old.media_dir, n_files=old.n_files)
        manager.submit(job)
        return jsonify({"id": nid})

    @app.get("/api/jobs")
    def list_jobs():
        jobs = sorted(manager.jobs.values(), key=lambda j: -j.created)[:30]
        return jsonify([j.public() for j in jobs])

    @app.get("/api/jobs/<jid>")
    def job_status(jid):
        job = manager.jobs.get(jid)
        if not job:
            abort(404)
        return jsonify(job.public())

    @app.post("/api/jobs/<jid>/cancel")
    def cancel(jid):
        _require_local_request()
        job = manager.jobs.get(jid)
        if not job:
            abort(404)
        job.cancel = True
        if job.status == "queued":
            job.status = "cancelled"
        return jsonify(job.public())

    @app.delete("/api/jobs/<jid>")
    def delete_job(jid):
        _require_local_request()
        job = manager.jobs.get(jid)
        if not job:
            abort(404)
        if job.status in ("queued", "running"):
            return jsonify({"error": "진행 중인 작업은 먼저 취소해 주세요."}), 409
        # remakes share the original upload folder: keep it while another job still uses it
        in_use = any(j is not job and j.media_dir == job.media_dir for j in manager.jobs.values())
        if in_use:
            shutil.rmtree(job.folder / "output", ignore_errors=True)
        else:
            shutil.rmtree(job.folder, ignore_errors=True)
            if job.media_dir and job.media_dir.exists():
                owner = job.media_dir
                while owner.parent != WORKSPACE / "jobs" and owner.parent != owner:
                    owner = owner.parent
                shutil.rmtree(owner, ignore_errors=True)       # the job that uploaded the files
        manager.jobs.pop(jid, None)
        return jsonify({"ok": True})

    @app.get("/api/jobs/<jid>/files/<kind>")
    def job_file(jid, kind):
        job = manager.jobs.get(jid)
        if not job or job.status != "done" or kind not in OUTPUT_KINDS:
            abort(404)
        name = job.result.get("files", {}).get(kind)
        if not name:
            abort(404)
        out = (job.folder / "output").resolve()
        path = (out / name).resolve()
        if path.parent != out or not path.exists():
            abort(404)
        download = request.args.get("download") == "1"
        return send_file(path, as_attachment=download, download_name=name, conditional=True)

    return app


def run(host: str = "127.0.0.1", port: int = 7860, open_browser: bool = True):
    setup_logging(False)
    app = create_app()
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"
    print(f"\n  JJ AI 영상 스튜디오 v{__version__}\n  브라우저에서 열기: {url}\n  작업 폴더: {WORKSPACE}\n  종료: Ctrl+C\n")
    if not get_key("YOUTUBE_API_KEY"):
        print("  (유튜브 학습을 쓰려면 화면 오른쪽 위 [설정]에서 유튜브 API 키를 넣어 주세요)\n")
    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)
