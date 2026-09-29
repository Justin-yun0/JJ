"""Persistent render queue for the server edition."""
from __future__ import annotations

import os
import queue
import re
import secrets
import shutil
import threading
import time
import traceback
from pathlib import Path

from ..config import ASPECTS, Settings
from ..media import AUDIO_EXT, IMAGE_EXT, VIDEO_EXT
from ..styles import STYLE_NAMES
from ..utils import log
from .config import ServerConfig
from .db import DB

GENRES = {"auto", "edm", "pop", "acoustic", "cinematic", "piano", "lofi"}
OUTPUT_STEM = "video"


class Cancelled(Exception):
    pass


def new_job_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4)


def safe_filename(name: str, fallback: str = "file") -> str:
    name = Path(name or "").name
    name = re.sub(r"[^\w\-.가-힣 ]+", "_", name).strip(" .") or fallback
    return name[-120:]


def clean_options(raw: dict | None) -> dict:
    """Whitelist and normalise the options a client may send."""
    raw = raw or {}
    opt: dict = {}
    style = str(raw.get("style", "auto"))
    opt["style"] = style if style in STYLE_NAMES or style == "auto" else "auto"
    aspect = str(raw.get("aspect", "auto"))
    opt["aspect"] = aspect if aspect in ASPECTS or aspect == "auto" else "auto"
    try:
        d = float(raw.get("duration")) if raw.get("duration") not in (None, "", "auto") else None
    except (TypeError, ValueError):
        d = None
    opt["duration"] = None if d is None else float(min(600.0, max(8.0, d)))
    title = str(raw.get("title") or "").strip()
    opt["title"] = title[:40] or None
    music = str(raw.get("music", "auto"))
    opt["music"] = music if music in ("auto", "none", "file") else "auto"
    genre = str(raw.get("genre", "auto"))
    opt["genre"] = genre if genre in GENRES else "auto"
    captions = str(raw.get("captions", "auto"))
    opt["captions"] = captions if captions in ("auto", "speech", "story", "off") else "auto"
    quality = str(raw.get("quality", "standard"))
    opt["quality"] = quality if quality in ("draft", "standard", "high") else "standard"
    for k in ("intro", "outro", "sfx"):
        opt[k] = bool(raw.get(k, True))
    lang = str(raw.get("lang", "ko"))
    opt["lang"] = lang if lang in ("ko", "en") else "ko"
    try:
        opt["seed"] = int(raw["seed"]) if raw.get("seed") not in (None, "") else None
    except (TypeError, ValueError):
        opt["seed"] = None
    return opt


class JobRunner:
    def __init__(self, db: DB, cfg: ServerConfig):
        self.db, self.cfg = db, cfg
        self.q: queue.Queue = queue.Queue()
        self.live: dict[str, dict] = {}
        self.cancel: set[str] = set()
        self.delete_after: set[str] = set()
        self._lock = threading.Lock()
        self._recover()
        for k in range(cfg.concurrent_jobs):
            threading.Thread(target=self._worker, name=f"render-{k}", daemon=True).start()

    # ------------------------------------------------------------ paths
    def folder(self, job_id: str) -> Path:
        return self.cfg.jobs_dir / job_id

    def media_dir(self, job_id: str) -> Path:
        return self.folder(job_id) / "media"

    def out_dir(self, job_id: str) -> Path:
        return self.folder(job_id) / "output"

    def music_file(self, job_id: str) -> Path | None:
        for p in self.folder(job_id).glob("music.*"):
            return p
        return None

    # ------------------------------------------------------------ lifecycle
    def _recover(self):
        for job in self.db.jobs_with_status("running"):
            self.db.update_job(job["id"], status="error", finished=time.time(),
                               message="서버가 다시 시작되어 중단되었습니다", error="'다시 만들기'를 눌러 주세요.")
        for job in self.db.jobs_with_status("queued"):
            self.q.put(job["id"])

    def create_draft(self, user_id: int, parent: str | None = None) -> str:
        jid = new_job_id()
        self.media_dir(jid).mkdir(parents=True, exist_ok=True)
        self.out_dir(jid).mkdir(parents=True, exist_ok=True)
        self.db.create_job(jid, user_id, "uploading", parent)
        return jid

    def add_file(self, job_id: str, storage, taken_ms: float | None = None) -> tuple[str, int]:
        """Save one uploaded file. Returns (kind, bytes)."""
        name = safe_filename(storage.filename or "file")
        ext = Path(name).suffix.lower()
        if ext in AUDIO_EXT:
            for old in self.folder(job_id).glob("music.*"):
                old.unlink()
            dest = self.folder(job_id) / f"music{ext}"
            kind = "music"
        elif ext in IMAGE_EXT or ext in VIDEO_EXT:
            idx = len(list(self.media_dir(job_id).iterdir()))
            dest = self.media_dir(job_id) / f"{idx:04d}_{name}"
            kind = "video" if ext in VIDEO_EXT else "image"
        else:
            raise ValueError(f"지원하지 않는 파일 형식입니다: {name}")
        tmp = dest.with_name(dest.name + ".part")
        storage.save(tmp)
        size = tmp.stat().st_size
        if size == 0:
            tmp.unlink()
            raise ValueError(f"빈 파일입니다: {name}")
        os.replace(tmp, dest)
        if taken_ms:
            try:
                t = float(taken_ms) / 1000.0
                if 946684800 < t < time.time() + 86400:     # 2000-01-01 .. tomorrow
                    os.utime(dest, (t, t))
            except (TypeError, ValueError, OSError):
                pass
        return kind, size

    def media_stats(self, job_id: str) -> tuple[int, int]:
        files = [p for p in self.media_dir(job_id).glob("*") if p.is_file() and not p.name.endswith(".part")]
        music = self.music_file(job_id)
        size = sum(p.stat().st_size for p in files) + (music.stat().st_size if music else 0)
        return len(files), size

    def start(self, job_id: str, options: dict) -> None:
        count, size = self.media_stats(job_id)
        if count == 0:
            raise ValueError("사진이나 영상을 한 개 이상 올려 주세요.")
        self.db.update_job(job_id, status="queued", options=options, media_count=count, upload_bytes=size,
                           message="대기 중", progress=0.0, stage="", error="", title=options.get("title") or "")
        self.q.put(job_id)

    def remix(self, parent: dict, user_id: int, options: dict) -> str:
        if parent["inputs_deleted"] or not self.media_dir(parent["id"]).exists():
            raise ValueError("원본 사진·영상이 보관 기간이 지나 삭제되었습니다. 새로 올려 주세요.")
        jid = self.create_draft(user_id, parent=parent["id"])
        src_media = self.media_dir(parent["id"])
        for p in src_media.iterdir():
            if p.is_file():
                _link_or_copy(p, self.media_dir(jid) / p.name)
        music = self.music_file(parent["id"])
        if music:
            _link_or_copy(music, self.folder(jid) / music.name)
        self.start(jid, options)
        return jid

    def request_cancel(self, job_id: str) -> None:
        job = self.db.job(job_id)
        if not job:
            return
        if job["status"] == "queued":
            self.db.update_job(job_id, status="cancelled", message="취소되었습니다", finished=time.time())
        elif job["status"] == "running":
            with self._lock:
                self.cancel.add(job_id)

    def delete(self, job_id: str) -> None:
        job = self.db.job(job_id)
        if not job:
            return
        if job["status"] == "running":
            with self._lock:
                self.cancel.add(job_id)
                self.delete_after.add(job_id)
            return
        if job["status"] == "queued":
            self.db.update_job(job_id, status="cancelled")
        self._purge(job_id)

    def _purge(self, job_id: str) -> None:
        shutil.rmtree(self.folder(job_id), ignore_errors=True)
        self.db.delete_job(job_id)
        self.live.pop(job_id, None)

    def view(self, job: dict) -> dict:
        """Public representation merged with live progress."""
        live = self.live.get(job["id"], {})
        progress = live.get("progress", job["progress"])
        started = job.get("started")
        elapsed = ((job.get("finished") or time.time()) - started) if started else 0.0
        eta = None
        if job["status"] == "running" and progress > 0.08:
            eta = round(elapsed * (1 - progress) / progress)
        result = job.get("result") or {}
        return {
            "id": job["id"], "status": job["status"], "progress": round(progress, 4),
            "stage": live.get("stage", job["stage"]), "message": live.get("message", job["message"]),
            "error": job["error"], "title": result.get("title") or job["title"] or "",
            "created": job["created"], "finished": job.get("finished"), "elapsed": round(elapsed, 1), "eta": eta,
            "media_count": job["media_count"], "options": job.get("options") or {},
            "result": {k: v for k, v in result.items() if k != "files"},
            "files": sorted((result.get("files") or {}).keys()),
            "can_remix": not job["inputs_deleted"] and job["status"] in ("done", "error", "cancelled"),
            "queue_position": self._queue_position(job["id"]) if job["status"] == "queued" else None,
        }

    def _queue_position(self, job_id: str) -> int:
        queued = [j["id"] for j in self.db.jobs_with_status("queued")]
        running = len(self.db.jobs_with_status("running"))
        return (queued.index(job_id) + 1 + running) if job_id in queued else 0

    # ------------------------------------------------------------ worker
    def _settings(self, job: dict) -> Settings:
        o = job.get("options") or {}
        jid = job["id"]
        music = "auto"
        if o.get("music") == "none":
            music = "none"
        elif o.get("music") == "file" and self.music_file(jid):
            music = str(self.music_file(jid))
        style = o.get("style", "auto")
        if style == "auto" and o.get("aspect") == "9:16":
            style = "shorts"
        return Settings(
            inputs=[str(self.media_dir(jid))], output=str(self.out_dir(jid) / f"{OUTPUT_STEM}.mp4"),
            style=style, aspect=o.get("aspect", "auto"), quality=o.get("quality", self.cfg.default_quality),
            duration=o.get("duration"), title=o.get("title"), music=music,
            music_genre=None if o.get("genre") in (None, "auto") else o.get("genre"),
            captions=o.get("captions", "auto"), intro=o.get("intro", True), outro=o.get("outro", True),
            sfx=o.get("sfx", True), lang=o.get("lang", "ko"), seed=o.get("seed"), quiet=True,
        )

    def _worker(self):
        from ..pipeline import create_video

        while True:
            jid = self.q.get()
            job = self.db.job(jid)
            if not job or job["status"] != "queued":
                continue
            now = time.time()
            self.db.update_job(jid, status="running", started=now, message="시작하는 중", progress=0.0)
            state = {"last": 0.0, "stage": ""}

            def cb(p, stage, msg, jid=jid, state=state):
                if jid in self.cancel:
                    raise Cancelled()
                self.live[jid] = {"progress": p, "stage": stage, "message": msg}
                t = time.time()
                if t - state["last"] > 2.0 or stage != state["stage"]:
                    state["last"], state["stage"] = t, stage
                    self.db.update_job(jid, progress=p, stage=stage, message=msg)

            try:
                res = create_video(self._settings(job), cb)
                files = {}
                for kind, path in (("video", res.video), ("srt", res.srt), ("thumbnail", res.thumbnail),
                                   ("youtube", res.youtube)):
                    if path and Path(path).exists():
                        files[kind] = Path(path).name
                youtube_text = Path(res.youtube).read_text(encoding="utf-8") if res.youtube else ""
                result = {"title": res.title, "style": res.style, "duration": round(res.duration, 1),
                          "music": res.music, "ai": res.plan_source, "stats": res.stats, "files": files,
                          "youtube_text": youtube_text,
                          "size": Path(res.video).stat().st_size if Path(res.video).exists() else 0}
                self.db.update_job(jid, status="done", progress=1.0, stage="finish", message="완료!",
                                   finished=time.time(), result=result, title=res.title)
            except Cancelled:
                self.db.update_job(jid, status="cancelled", message="취소되었습니다", finished=time.time())
            except Exception as exc:
                log.error("작업 실패 %s: %s\n%s", jid, exc, traceback.format_exc())
                friendly = str(exc) if isinstance(exc, ValueError) else f"영상 제작 중 오류가 발생했습니다: {exc}"
                self.db.update_job(jid, status="error", message="오류가 발생했습니다", error=friendly[:500],
                                   finished=time.time())
            finally:
                self.live.pop(jid, None)
                with self._lock:
                    self.cancel.discard(jid)
                    purge = jid in self.delete_after
                    self.delete_after.discard(jid)
                if purge:
                    self._purge(jid)


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
