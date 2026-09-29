"""Flask web app: drag & drop media, pick a style, watch progress, preview and download.

Runs locally (127.0.0.1) - your photos never leave your computer unless you enable Claude,
which only receives small thumbnails.
"""
from __future__ import annotations

import os
import queue
import re
import threading
import time
import traceback
import uuid
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

from .. import __version__
from ..config import Settings
from ..media import AUDIO_EXT, IMAGE_EXT, VIDEO_EXT
from ..styles import list_styles
from ..utils import ROOT_DIR, log, setup_logging

WEB_DIR = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("AIVIDEO_WORKSPACE", ROOT_DIR / "workspace"))


class Cancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    folder: Path
    settings: Settings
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

    def public(self) -> dict:
        elapsed = (self.finished or time.time()) - self.started if self.started else 0.0
        eta = None
        if self.status == "running" and self.progress > 0.08:
            eta = elapsed * (1 - self.progress) / self.progress
        return {"id": self.id, "status": self.status, "progress": round(self.progress, 4), "stage": self.stage,
                "message": self.message, "error": self.error, "elapsed": round(elapsed, 1),
                "eta": None if eta is None else round(eta), "result": self.result,
                "title": self.result.get("title", ""), "created": self.created}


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
                job.result = {
                    "title": res.title, "style": res.style, "duration": round(res.duration, 1), "music": res.music,
                    "ai": res.plan_source, "stats": res.stats,
                    "files": {k: Path(v).name for k, v in (("video", res.video), ("srt", res.srt),
                                                            ("thumbnail", res.thumbnail), ("youtube", res.youtube))
                              if v and Path(v).exists() and Path(v).parent == out},
                }
                if res.youtube and Path(res.youtube).exists():
                    job.result["youtube_text"] = Path(res.youtube).read_text(encoding="utf-8")
                job.status, job.progress, job.message = "done", 1.0, "완료!"
            except Cancelled:
                job.status, job.message = "cancelled", "취소되었습니다"
            except Exception as exc:  # report, keep the server alive
                log.error("작업 실패: %s\n%s", exc, traceback.format_exc())
                job.status, job.error, job.message = "error", str(exc), "오류가 발생했습니다"
            finally:
                job.finished = time.time()


def _safe_name(name: str) -> str:
    name = Path(name).name
    name = re.sub(r"[^\w\-.가-힣 ]+", "_", name).strip() or "file"
    return name[:120]


def create_app() -> Flask:
    app = Flask(__name__, static_folder=str(WEB_DIR / "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 ** 3
    manager = JobManager()
    WORKSPACE.mkdir(parents=True, exist_ok=True)

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR / "templates", "index.html")

    @app.get("/api/info")
    def info():
        from ..ai import claude, transcribe

        return jsonify({
            "version": __version__,
            "styles": [{"name": s.name, "label": s.label, "description": s.description,
                        "aspect": s.default_aspect, "genre": s.music_genre} for s in list_styles()],
            "claude": claude.available(),
            "whisper": transcribe.backend() or "",
            "accept": sorted(IMAGE_EXT | VIDEO_EXT | AUDIO_EXT),
        })

    @app.post("/api/jobs")
    def create_job():
        files = request.files.getlist("files")
        if not files:
            return jsonify({"error": "사진이나 영상을 올려주세요."}), 400
        jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        folder = WORKSPACE / "jobs" / jid
        media_dir = folder / "media"
        out_dir = folder / "output"
        media_dir.mkdir(parents=True)
        out_dir.mkdir(parents=True)
        n_visual = 0
        music_path = None
        for k, f in enumerate(files):
            name = _safe_name(f.filename or f"file{k}")
            ext = Path(name).suffix.lower()
            if ext in AUDIO_EXT:
                music_path = folder / ("music" + ext)
                f.save(music_path)
                continue
            if ext not in IMAGE_EXT and ext not in VIDEO_EXT:
                continue
            f.save(media_dir / f"{k:04d}_{name}")
            n_visual += 1
        if n_visual == 0:
            return jsonify({"error": "지원되는 사진/영상 파일이 없습니다."}), 400
        form = request.form

        def num(key, default=None):
            try:
                return float(form.get(key)) if form.get(key) not in (None, "", "auto") else default
            except ValueError:
                return default

        music_mode = form.get("music", "auto")
        if music_mode == "file" and music_path:
            music = str(music_path)
        elif music_mode == "none":
            music = "none"
        else:
            music = str(music_path) if (music_path and music_mode != "ai") else "auto"
        title = (form.get("title") or "").strip() or None
        s = Settings(
            inputs=[str(media_dir)], output=str(out_dir / "AI_편집_영상.mp4"),
            style=form.get("style", "auto"), aspect=form.get("aspect", "auto"), quality=form.get("quality", "standard"),
            duration=num("duration"), title=title, subtitle=(form.get("subtitle") or None),
            music=music, music_genre=(form.get("genre") or None) if form.get("genre") not in ("", "auto") else None,
            captions=form.get("captions", "auto"), intro=form.get("intro", "1") == "1",
            outro=form.get("outro", "1") == "1", sfx=form.get("sfx", "1") == "1",
            lang=form.get("lang", "ko"), order=form.get("order", "auto"), quiet=True,
        )
        if s.style == "auto" and s.aspect == "9:16":
            s.style = "shorts"
        # the folder name is meaningless here - keep auto titles content-based
        manager.submit(Job(jid, folder, s))
        return jsonify({"id": jid})

    @app.get("/api/jobs")
    def list_jobs():
        jobs = sorted(manager.jobs.values(), key=lambda j: -j.created)[:20]
        return jsonify([j.public() for j in jobs])

    @app.get("/api/jobs/<jid>")
    def job_status(jid):
        job = manager.jobs.get(jid)
        if not job:
            abort(404)
        return jsonify(job.public())

    @app.post("/api/jobs/<jid>/cancel")
    def cancel(jid):
        job = manager.jobs.get(jid)
        if not job:
            abort(404)
        job.cancel = True
        if job.status == "queued":
            job.status = "cancelled"
        return jsonify(job.public())

    @app.get("/api/jobs/<jid>/files/<kind>")
    def job_file(jid, kind):
        job = manager.jobs.get(jid)
        if not job or job.status != "done":
            abort(404)
        name = job.result.get("files", {}).get(kind)
        if not name:
            abort(404)
        path = (job.folder / "output" / name).resolve()
        if path.parent != (job.folder / "output").resolve() or not path.exists():
            abort(404)
        download = request.args.get("download") == "1"
        return send_file(path, as_attachment=download, download_name=name, conditional=True)

    return app


def run(host: str = "127.0.0.1", port: int = 7860, open_browser: bool = True):
    setup_logging(False)
    app = create_app()
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"
    print(f"\n  JJ AI 영상 스튜디오 v{__version__}\n  브라우저에서 열기: {url}\n  작업 폴더: {WORKSPACE}\n  종료: Ctrl+C\n")
    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)
