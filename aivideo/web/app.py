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
TRISTATE = ("letterbox", "grain", "date_stamp", "collage", "timelapse", "slow_motion", "stickers", "transition_fx", "caption_variety")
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
    inputs: list = field(default_factory=list)        # folders/files the video is made from (read in place)
    owned: Path | None = None                         # upload folder the app created (never the user's own folders)
    source: str = "upload"                            # upload | local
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
                "title": self.result.get("title", ""), "created": self.created, "n_files": self.n_files,
                "source": self.source}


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
                    "request": res.request, "learned": res.learned, "notes": res.notes, "chapters": res.chapters, "captions": res.captions,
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


MEDIA_EXT = IMAGE_EXT | VIDEO_EXT | AUDIO_EXT
_UID = re.compile(r"^[0-9a-f]{16,32}$")
SCAN_LIMIT = 20000          # files; a whole drive picked by mistake must not hang the app


def scan_sources(paths: list[str]) -> dict:
    """What a set of local folders/files contains (for the page, before anything is made)."""
    sources, seen = [], set()
    total = {"images": 0, "videos": 0, "audio": 0, "bytes": 0}
    music = None
    for raw in paths:
        p = Path(str(raw).strip().strip('"').strip("'")).expanduser()
        if not str(raw).strip() or not p.exists():
            raise ValueError(f"찾을 수 없는 경로입니다: {raw}")
        p = p.resolve()
        if str(p) in seen:
            continue
        seen.add(str(p))
        info = {"path": str(p), "name": p.name or str(p), "kind": "folder" if p.is_dir() else "file",
                "images": 0, "videos": 0, "audio": 0, "bytes": 0, "folders": []}
        files = []
        if p.is_dir():
            sub = {}
            for n, q in enumerate(p.rglob("*")):
                if n > SCAN_LIMIT * 3:
                    raise ValueError("폴더가 너무 큽니다 (파일 수만 개 이상). 영상에 쓸 사진·영상이 든 폴더만 골라 주세요.")
                if q.is_file() and not q.name.startswith(".") and q.suffix.lower() in MEDIA_EXT:
                    files.append(q)
                    rel = q.relative_to(p).parts
                    if len(rel) > 1:
                        sub[rel[0]] = sub.get(rel[0], 0) + 1
            info["folders"] = [{"name": k, "files": v} for k, v in sorted(sub.items())][:40]
        elif p.suffix.lower() in MEDIA_EXT:
            files.append(p)
        for q in files:
            ext = q.suffix.lower()
            kind = "images" if ext in IMAGE_EXT else "videos" if ext in VIDEO_EXT else "audio"
            info[kind] += 1
            if kind == "audio" and music is None:
                music = str(q)
            try:
                info["bytes"] += q.stat().st_size
            except OSError:
                pass
        for k in total:
            total[k] += info[k]
        sources.append(info)
    if total["images"] + total["videos"] > SCAN_LIMIT:
        raise ValueError(f"사진·영상이 너무 많습니다 ({total['images'] + total['videos']}개). {SCAN_LIMIT}개 이하로 골라 주세요.")
    return {"sources": sources, "total": total, "music": music}


_PICK_LOCK = threading.Lock()
_TK_DIALOG = r"""
import json, sys
import tkinter as tk
from tkinter import filedialog
mode = sys.argv[1]
root = tk.Tk()
root.withdraw()
try:
    root.attributes("-topmost", True)
    root.lift()
    root.focus_force()
except Exception:
    pass
root.update()
if mode == "folder":
    p = filedialog.askdirectory(parent=root, title="영상으로 만들 사진·영상 폴더를 고르세요", mustexist=True)
    out = [p] if p else []
else:
    exts = " ".join("*" + e for e in sys.argv[2].split(","))
    ps = filedialog.askopenfilenames(parent=root, title="사진·영상 파일을 고르세요 (Ctrl/Shift로 여러 개)",
                                     filetypes=[("사진 · 영상 · 음악", exts), ("모든 파일", "*.*")])
    out = list(ps or [])
root.destroy()
sys.stdout.write(json.dumps(out))
"""


def native_pick(mode: str) -> list[str]:
    """Open this PC's own folder/file chooser (the app runs on the same computer), so photos and videos
    are read where they are: nothing is uploaded or copied. Raises RuntimeError when no chooser exists."""
    import subprocess
    import sys

    if not _PICK_LOCK.acquire(blocking=False):
        raise RuntimeError("이미 선택 창이 열려 있습니다. 작업 표시줄에서 창을 찾아 주세요.")
    try:
        if sys.platform == "darwin":
            script = ('POSIX path of (choose folder with prompt "영상으로 만들 폴더를 고르세요")' if mode == "folder" else
                      'set fs to choose file with prompt "사진·영상 파일을 고르세요" with multiple selections allowed\n'
                      'set out to ""\nrepeat with f in fs\nset out to out & POSIX path of f & linefeed\nend repeat\nout')
            r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=1800)
            if r.returncode != 0:
                return []          # cancelled
            return [x for x in r.stdout.splitlines() if x.strip()]
        exts = ",".join(sorted(MEDIA_EXT))
        r = subprocess.run([sys.executable, "-c", _TK_DIALOG, mode, exts], capture_output=True, timeout=1800,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode("utf-8", "replace")[-300:] or "선택 창을 열 수 없습니다")
        return [str(Path(x)) for x in json.loads(r.stdout.decode("utf-8") or "[]")]
    except subprocess.TimeoutExpired:
        return []
    finally:
        _PICK_LOCK.release()


def picker_available() -> bool:
    import importlib.util
    import sys

    return sys.platform == "darwin" or importlib.util.find_spec("tkinter") is not None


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
    d = str(raw.get("date") or "").strip()
    out["date"] = d if re.fullmatch(r"(19|20)\d\d-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])", d) else ""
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
        duration=opts["duration"], title=opts["title"] or None, date=opts.get("date") or None, subtitle=opts["subtitle"] or None,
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
        stickers=opts["stickers"], transition_fx=opts["transition_fx"], caption_variety=opts["caption_variety"],
        folder_music=False,           # "AI 자동 작곡" means composed music even when the folder holds an mp3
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


LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}


def _require_local_request():
    # state-changing calls must come from our own page (blocks cross-site form posts to localhost)
    if request.headers.get("X-Requested-With") != "aivideo":
        abort(400)


def _uploads_root() -> Path:
    return WORKSPACE / "uploads"


def _media_root(media: Path) -> Path:
    """A dropped folder keeps its name: when everything sits in one top folder, that folder is the input
    (its name becomes the title, its sub-folders the chapters)."""
    entries = [e for e in media.iterdir() if not e.name.startswith(".") and not e.name.endswith(".part")
               and (e.is_file() or any(f.is_file() for f in e.rglob("*")))]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return media


def cleanup_uploads(max_age_h: float = 48.0) -> None:
    """Uploads that never became a video (browser closed mid-way) are removed after two days."""
    root = _uploads_root()
    if not root.exists():
        return
    now = time.time()
    for d in root.iterdir():
        try:
            if (d / ".incomplete").exists() and now - d.stat().st_mtime > max_age_h * 3600:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def create_app() -> Flask:
    load_env()
    app = Flask(__name__, static_folder=str(WEB_DIR / "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 ** 3        # per file: uploads are one request per file
    manager = JobManager()
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    cleanup_uploads()
    app.extensions["aivideo"] = {"manager": manager}

    @app.before_request
    def only_this_computer():
        # the page can read local folders: refuse requests addressed to any other host name
        # (a web page that points its own domain at 127.0.0.1 must not be able to use this app)
        host = request.host or ""
        name = host.split("]")[0] + "]" if host.startswith("[") else host.rsplit(":", 1)[0]
        if name not in LOCAL_HOSTS and name not in app.config.get("EXTRA_HOSTS", ()):
            abort(403)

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
        data["picker"] = picker_available()
        return jsonify(data)

    # ---- photos/videos read in place (no upload) ------------------------------------------
    @app.post("/api/local/pick")
    def local_pick():
        _require_local_request()
        body = request.get_json(silent=True) or {}
        mode = "files" if body.get("mode") == "files" else "folder"
        try:
            paths = native_pick(mode)
        except Exception as exc:
            log.warning("선택 창 오류: %s", exc)
            return jsonify({"error": "이 PC에서 선택 창을 열 수 없습니다. 폴더 경로를 붙여 넣거나 파일을 끌어다 놓아 주세요.",
                            "detail": str(exc)[:300]}), 501
        if not paths:
            return jsonify({"paths": [], "sources": [], "total": {}})
        try:
            data = scan_sources(paths)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        data["paths"] = [x["path"] for x in data["sources"]]
        return jsonify(data)

    @app.post("/api/local/scan")
    def local_scan():
        _require_local_request()
        body = request.get_json(silent=True) or {}
        paths = [str(x) for x in (body.get("paths") or [])][:200]
        if not paths:
            return jsonify({"error": "폴더나 파일 경로를 입력해 주세요."}), 400
        try:
            data = scan_sources(paths)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        data["paths"] = [x["path"] for x in data["sources"]]
        return jsonify(data)

    # ---- browser uploads: one streamed request per file (resumable, no size/count limits) ----
    @app.post("/api/uploads")
    def new_upload():
        _require_local_request()
        uid = uuid.uuid4().hex
        d = _uploads_root() / uid / "media"
        d.mkdir(parents=True)
        (d.parent / ".incomplete").touch()
        return jsonify({"id": uid})

    def _upload_dir(uid: str) -> Path:
        if not _UID.match(uid or ""):
            abort(404)
        d = _uploads_root() / uid / "media"
        if not d.is_dir():
            abort(404)
        return d

    def _upload_target(media: Path, rel: str) -> Path:
        parts = [p for p in re.split(r"[\\/]+", rel or "") if p and p not in (".", "..")]
        if not parts:
            abort(400)
        name = _safe_name(parts[-1])
        if Path(name).suffix.lower() not in MEDIA_EXT:
            abort(415)
        subdirs = [d for d in (_safe_dir(x) for x in parts[:-1][:3]) if d]
        return media.joinpath(*subdirs, name)

    @app.get("/api/uploads/<uid>")
    def upload_state(uid):
        media = _upload_dir(uid)
        done = {}
        for f in media.rglob("*"):
            if f.is_file() and not f.name.endswith(".part"):
                done[f.relative_to(media).as_posix()] = f.stat().st_size
        return jsonify({"id": uid, "files": done})

    @app.put("/api/uploads/<uid>/file")
    def upload_file(uid):
        _require_local_request()
        media = _upload_dir(uid)
        dest = _upload_target(media, request.args.get("path", ""))
        try:
            size = int(request.args.get("size", "-1"))
        except ValueError:
            size = -1
        k = 2
        while dest.exists() and size >= 0 and dest.stat().st_size != size:     # a different file, same cleaned name
            base = dest.stem.rsplit("~", 1)[0] if k > 2 else dest.stem
            dest = dest.with_name(f"{base}~{k}{dest.suffix}")
            k += 1
        if dest.exists():
            return jsonify({"ok": True, "size": dest.stat().st_size, "skipped": True})
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        written = 0
        try:
            with open(part, "wb") as fh:
                stream = request.stream
                while True:
                    chunk = stream.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    written += len(chunk)
        except Exception as exc:
            part.unlink(missing_ok=True)
            return jsonify({"error": f"파일을 받는 중 끊겼습니다: {exc}"}), 400
        if size >= 0 and written != size:
            part.unlink(missing_ok=True)
            return jsonify({"error": f"파일이 끝까지 오지 않았습니다 ({written}/{size} 바이트)"}), 400
        os.replace(part, dest)
        try:
            ts = float(request.args.get("mtime", "0")) / 1000.0
            if 946684800 < ts < time.time() + 86400:
                os.utime(dest, (ts, ts))
        except (TypeError, ValueError, OSError):
            pass
        return jsonify({"ok": True, "size": written})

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
        """A new video from photos/videos read in place ({"local": [paths]}) or from an upload ({"upload": id})."""
        _require_local_request()
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "잘못된 요청입니다."}), 400
        opts = clean_options(body.get("options") or {})
        jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        owned, inputs = None, [str(x) for x in (body.get("local") or [])][:200]
        if body.get("upload"):
            media = _upload_dir(str(body["upload"]))
            owned = media.parent
            inputs.append(str(_media_root(media)))
        if not inputs:
            return jsonify({"error": "사진이나 영상을 골라 주세요."}), 400
        try:
            scan = scan_sources(inputs)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        inputs = [x["path"] for x in scan["sources"]]
        source = "upload" if owned is not None and len(inputs) == 1 else "local"
        n_visual = scan["total"]["images"] + scan["total"]["videos"]
        if n_visual == 0:
            return jsonify({"error": "지원되는 사진/영상 파일이 없습니다."}), 400
        if owned is not None:
            (owned / ".incomplete").unlink(missing_ok=True)
        folder = WORKSPACE / "jobs" / jid
        (folder / "output").mkdir(parents=True)
        s = settings_from(opts, inputs, str(folder / "output" / "AI_편집_영상.mp4"), scan["music"])
        job = Job(jid, folder, s, options=opts, inputs=inputs, owned=owned, source=source, n_files=n_visual)
        manager.submit(job)
        return jsonify({"id": jid})

    @app.post("/api/jobs/<jid>/remix")
    def remix(jid):
        _require_local_request()
        old = manager.jobs.get(jid)
        if not old or not old.inputs or not all(Path(p).exists() for p in old.inputs):
            return jsonify({"error": "원본 사진·영상을 찾을 수 없어 다시 만들 수 없습니다. 새로 골라 주세요."}), 410
        body = request.get_json(silent=True) or {}
        opts = clean_options(body)
        nid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        folder = WORKSPACE / "jobs" / nid
        (folder / "output").mkdir(parents=True)
        music_file = old.settings.music if old.settings.music not in ("auto", "none", "", None) else None
        s = settings_from(opts, list(old.inputs), str(folder / "output" / "AI_편집_영상.mp4"), music_file)
        edits = body.get("caption_edits")
        if isinstance(edits, dict):       # captions rewritten on the result page
            s.caption_edits = {str(k)[:40]: str(v)[:200] for k, v in list(edits.items())[:500]}
        if body.get("same_edit"):         # same seed -> the same edit, only the captions change
            s.seed = (old.result.get("stats") or {}).get("seed")
        job = Job(nid, folder, s, options=opts, inputs=list(old.inputs), owned=old.owned, source=old.source,
                  n_files=old.n_files)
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
        shutil.rmtree(job.folder, ignore_errors=True)             # this video's outputs
        # uploaded copies go when no other video (a remake) still uses them; folders read in place
        # (the creator's own photos) are never touched
        owned = job.owned
        if owned is not None and not any(j is not job and j.owned == owned for j in manager.jobs.values()):
            root = _uploads_root().resolve()
            if owned.resolve().parent == root:
                shutil.rmtree(owned, ignore_errors=True)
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
    if host not in ("127.0.0.1", "localhost", "0.0.0.0", "::"):
        app.config["EXTRA_HOSTS"] = {host}
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"
    print(f"\n  JJ AI 영상 스튜디오 v{__version__}\n  브라우저에서 열기: {url}\n  작업 폴더: {WORKSPACE}\n  종료: Ctrl+C\n")
    if not get_key("YOUTUBE_API_KEY"):
        print("  (유튜브 학습을 쓰려면 화면 오른쪽 위 [설정]에서 유튜브 API 키를 넣어 주세요)\n")
    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)
