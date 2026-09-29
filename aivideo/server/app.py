"""Server edition: multi-user Flask app serving the mobile PWA and the job API."""
from __future__ import annotations

import os
import re
import shutil
from datetime import timedelta
from pathlib import Path

from flask import Flask, abort, g, jsonify, request, send_file, send_from_directory, session

from .. import __version__
from ..utils import log, setup_logging
from . import auth
from .cleanup import Cleaner, dir_size, free_gb
from .config import ServerConfig, load_config
from .db import DB
from .jobs import JobRunner, clean_options

STATIC = Path(__file__).resolve().parent / "static"


def _route_caches(cfg: ServerConfig) -> None:
    """Keep analysis/transcript caches and speech models inside the data volume."""
    os.environ.setdefault("AIVIDEO_CACHE", str(cfg.cache_dir))
    os.environ.setdefault("HF_HOME", str(cfg.data_dir / "models"))
    from .. import analysis, utils
    from ..ai import transcribe

    utils.CACHE_DIR = analysis.CACHE_DIR = transcribe.CACHE_DIR = Path(os.environ["AIVIDEO_CACHE"])


def create_server_app(cfg: ServerConfig | None = None, start_background: bool = True) -> Flask:
    cfg = cfg or load_config()
    _route_caches(cfg)
    cfg.jobs_dir.mkdir(parents=True, exist_ok=True)
    db = DB(cfg.db_path)
    auth.ensure_admin(db, cfg.admin_user, cfg.admin_password, log)
    runner = JobRunner(db, cfg)
    cleaner = Cleaner(db, cfg, runner)
    if start_background:
        cleaner.start()
    throttle = auth.LoginThrottle()

    app = Flask(__name__, static_folder=str(STATIC), static_url_path="/static")
    app.config.update(
        SECRET_KEY=cfg.secret_key,
        MAX_CONTENT_LENGTH=(cfg.max_upload_mb + 16) * 1024 * 1024,
        SESSION_COOKIE_NAME="aivideo_session",
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=cfg.secure_cookies in ("1", "true", "yes") or (cfg.secure_cookies == "auto"
                                                                             and cfg.behind_proxy),
        PERMANENT_SESSION_LIFETIME=timedelta(days=cfg.session_days),
    )
    if cfg.behind_proxy:
        from werkzeug.middleware.proxy_fix import ProxyFix

        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
    app.extensions["aivideo"] = {"db": db, "runner": runner, "cleaner": cleaner, "cfg": cfg}
    login_required = auth.require_login(db)
    admin_required = auth.require_login(db, admin=True)

    @app.before_request
    def _csrf():
        if request.path.startswith("/api/") and not auth.csrf_ok():
            return jsonify({"error": "잘못된 요청입니다."}), 400

    @app.after_request
    def _headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; connect-src 'self'; worker-src 'self'; manifest-src 'self'; frame-ancestors 'none'; "
            "base-uri 'self'; form-action 'self'")
        if request.path.startswith("/api/"):
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @app.errorhandler(413)
    def _too_large(_):
        return jsonify({"error": f"파일이 너무 큽니다 (최대 {cfg.max_upload_mb}MB)."}), 413

    # ------------------------------------------------------------ app shell (PWA)
    @app.get("/")
    def index():
        resp = send_from_directory(STATIC, "index.html")
        resp.headers["Cache-Control"] = "no-cache"
        return resp

    @app.get("/sw.js")
    def service_worker():
        resp = send_from_directory(STATIC, "sw.js", mimetype="application/javascript")
        resp.headers["Cache-Control"] = "no-cache"
        resp.headers["Service-Worker-Allowed"] = "/"
        return resp

    @app.get("/manifest.webmanifest")
    def manifest():
        return send_from_directory(STATIC, "manifest.webmanifest", mimetype="application/manifest+json")

    @app.post("/share-target")
    def share_target_fallback():
        # normally handled inside the service worker; without it just open the app
        from flask import redirect

        return redirect("/", code=303)

    @app.get("/healthz")
    def healthz():
        return jsonify({"ok": True, "version": __version__})

    # ------------------------------------------------------------ account
    @app.get("/api/me")
    def me():
        from ..ai import claude, transcribe

        user = auth.current_user(db)
        return jsonify({
            "user": {"username": user["username"], "is_admin": bool(user["is_admin"])} if user else None,
            "signup": bool(cfg.signup_code), "version": __version__,
            "features": {"claude": claude.available(), "whisper": bool(transcribe.backend())},
            "limits": {"max_upload_mb": cfg.max_upload_mb, "max_files": cfg.max_files,
                       "retention_hours": cfg.retention_hours, "input_retention_hours": cfg.input_retention_hours},
        })

    def _client_ip() -> str:
        return request.remote_addr or "?"

    @app.post("/api/login")
    def login():
        data = request.get_json(silent=True) or {}
        username = str(data.get("username", "")).strip()
        password = str(data.get("password", ""))
        ip = _client_ip()
        if throttle.blocked(ip, username):
            return jsonify({"error": "로그인 시도가 너무 많습니다. 10분 뒤에 다시 시도해 주세요."}), 429
        user = db.user_by_name(username) if username else None
        if not user or not auth.check_password_hash(user["password_hash"], password):
            throttle.failed(ip, username)
            return jsonify({"error": "아이디 또는 비밀번호가 올바르지 않습니다."}), 401
        throttle.succeeded(ip, username)
        auth.login_user(user, bool(data.get("remember", True)))
        db.touch_login(user["id"])
        return jsonify({"ok": True, "user": {"username": user["username"], "is_admin": bool(user["is_admin"])}})

    @app.post("/api/logout")
    def logout():
        session.clear()
        return jsonify({"ok": True})

    @app.post("/api/signup")
    def signup():
        if not cfg.signup_code:
            abort(404)
        data = request.get_json(silent=True) or {}
        ip = _client_ip()
        if throttle.blocked(ip, "#signup"):
            return jsonify({"error": "시도가 너무 많습니다. 잠시 뒤에 다시 시도해 주세요."}), 429
        if str(data.get("code", "")).strip() != cfg.signup_code:
            throttle.failed(ip, "#signup")
            return jsonify({"error": "초대 코드가 올바르지 않습니다."}), 403
        username = str(data.get("username", "")).strip()
        password = str(data.get("password", ""))
        err = auth.validate_username(username) or auth.validate_password(password)
        if err:
            return jsonify({"error": err}), 400
        if db.user_by_name(username):
            return jsonify({"error": "이미 사용 중인 아이디입니다."}), 409
        uid = db.create_user(username, auth.hash_password(password))
        user = db.user_by_id(uid)
        auth.login_user(user, True)
        return jsonify({"ok": True, "user": {"username": username, "is_admin": False}})

    @app.post("/api/password")
    @login_required
    def change_password():
        data = request.get_json(silent=True) or {}
        if not auth.check_password_hash(g.user["password_hash"], str(data.get("current", ""))):
            return jsonify({"error": "현재 비밀번호가 올바르지 않습니다."}), 403
        new = str(data.get("new", ""))
        err = auth.validate_password(new)
        if err:
            return jsonify({"error": err}), 400
        db.set_password(g.user["id"], auth.hash_password(new))
        auth.login_user(db.user_by_id(g.user["id"]), True)
        return jsonify({"ok": True})

    # ------------------------------------------------------------ jobs
    def own_job(jid: str) -> dict:
        job = db.job(jid)
        if not job or job["user_id"] != g.user["id"]:
            abort(404)
        return job

    @app.get("/api/jobs")
    @login_required
    def list_jobs():
        return jsonify([runner.view(j) for j in db.jobs_for(g.user["id"])])

    @app.post("/api/jobs")
    @login_required
    def create_job():
        if db.active_count(g.user["id"]) >= cfg.max_active_jobs_per_user:
            return jsonify({"error": f"동시에 {cfg.max_active_jobs_per_user}개까지 만들 수 있습니다. "
                                     "진행 중인 작업이 끝난 뒤에 다시 시도해 주세요."}), 429
        return jsonify({"id": runner.create_draft(g.user["id"])})

    @app.post("/api/jobs/<jid>/files")
    @login_required
    def upload(jid):
        job = own_job(jid)
        if job["status"] != "uploading":
            return jsonify({"error": "이미 시작된 작업입니다."}), 409
        files = request.files.getlist("file")
        taken = request.form.getlist("taken")
        count, size = runner.media_stats(jid)
        saved = []
        for k, f in enumerate(files):
            if count >= cfg.max_files:
                return jsonify({"error": f"한 번에 최대 {cfg.max_files}개까지 올릴 수 있습니다."}), 413
            try:
                kind, n = runner.add_file(jid, f, taken[k] if k < len(taken) else None)
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
            size += n
            if kind != "music":
                count += 1
            if size > cfg.max_upload_mb * 1024 * 1024:
                return jsonify({"error": f"전체 용량이 {cfg.max_upload_mb}MB를 넘었습니다."}), 413
            saved.append(kind)
        return jsonify({"ok": True, "saved": saved, "count": count, "bytes": size})

    @app.post("/api/jobs/<jid>/start")
    @login_required
    def start_job(jid):
        job = own_job(jid)
        if job["status"] != "uploading":
            return jsonify({"error": "이미 시작된 작업입니다."}), 409
        if db.active_count(g.user["id"]) >= cfg.max_active_jobs_per_user:
            return jsonify({"error": "진행 중인 작업이 너무 많습니다. 잠시 뒤에 다시 시도해 주세요."}), 429
        try:
            runner.start(jid, clean_options(request.get_json(silent=True)))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(runner.view(db.job(jid)))

    @app.get("/api/jobs/<jid>")
    @login_required
    def job_status(jid):
        return jsonify(runner.view(own_job(jid)))

    @app.post("/api/jobs/<jid>/cancel")
    @login_required
    def cancel_job(jid):
        own_job(jid)
        runner.request_cancel(jid)
        return jsonify(runner.view(db.job(jid)))

    @app.delete("/api/jobs/<jid>")
    @login_required
    def delete_job(jid):
        own_job(jid)
        runner.delete(jid)
        return jsonify({"ok": True})

    @app.post("/api/jobs/<jid>/remix")
    @login_required
    def remix(jid):
        parent = own_job(jid)
        if db.active_count(g.user["id"]) >= cfg.max_active_jobs_per_user:
            return jsonify({"error": "진행 중인 작업이 너무 많습니다. 잠시 뒤에 다시 시도해 주세요."}), 429
        body = request.get_json(silent=True) or {}
        opts = dict(parent.get("options") or {})
        opts.pop("seed", None)          # a remix gets fresh music and choices unless a seed is given
        opts.update(body)
        try:
            new_id = runner.remix(parent, g.user["id"], clean_options(opts))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 410
        return jsonify(runner.view(db.job(new_id)))

    @app.get("/api/jobs/<jid>/file/<kind>")
    @login_required
    def job_file(jid, kind):
        job = own_job(jid)
        name = (job.get("result") or {}).get("files", {}).get(kind)
        if job["status"] != "done" or not name:
            abort(404)
        out = runner.out_dir(jid).resolve()
        path = (out / name).resolve()
        if path.parent != out or not path.exists():
            abort(404)
        title = re.sub(r'[\\/:*?"<>|\n\r]+', "_", (job.get("result") or {}).get("title") or "AI영상").strip() or "AI영상"
        ext = {"video": ".mp4", "thumbnail": ".jpg", "srt": ".srt", "youtube": ".txt"}.get(kind, path.suffix)
        suffix = {"thumbnail": "_썸네일", "youtube": "_유튜브설명"}.get(kind, "")
        resp = send_file(path, as_attachment=request.args.get("download") == "1",
                         download_name=f"{title}{suffix}{ext}", conditional=True, max_age=0)
        resp.headers["Cache-Control"] = "private, max-age=3600"
        return resp

    # ------------------------------------------------------------ admin
    @app.get("/api/admin/users")
    @admin_required
    def admin_users():
        return jsonify(db.users())

    @app.post("/api/admin/users")
    @admin_required
    def admin_add_user():
        data = request.get_json(silent=True) or {}
        username = str(data.get("username", "")).strip()
        password = str(data.get("password", ""))
        err = auth.validate_username(username) or auth.validate_password(password)
        if err:
            return jsonify({"error": err}), 400
        if db.user_by_name(username):
            return jsonify({"error": "이미 사용 중인 아이디입니다."}), 409
        db.create_user(username, auth.hash_password(password), bool(data.get("is_admin")))
        return jsonify({"ok": True})

    @app.delete("/api/admin/users/<int:uid>")
    @admin_required
    def admin_delete_user(uid):
        if uid == g.user["id"]:
            return jsonify({"error": "자기 자신은 삭제할 수 없습니다."}), 400
        for job in [j for j in db.all_jobs() if j["user_id"] == uid]:
            runner.delete(job["id"])
        db.delete_user(uid)
        return jsonify({"ok": True})

    @app.post("/api/admin/users/<int:uid>/password")
    @admin_required
    def admin_reset_password(uid):
        data = request.get_json(silent=True) or {}
        pw = str(data.get("password", ""))
        err = auth.validate_password(pw)
        if err:
            return jsonify({"error": err}), 400
        if not db.user_by_id(uid):
            abort(404)
        db.set_password(uid, auth.hash_password(pw))
        return jsonify({"ok": True})

    @app.get("/api/admin/status")
    @admin_required
    def admin_status():
        usage = shutil.disk_usage(cfg.data_dir)
        jobs = db.all_jobs()
        by_status: dict[str, int] = {}
        for j in jobs:
            by_status[j["status"]] = by_status.get(j["status"], 0) + 1
        return jsonify({
            "storage_used_mb": round(dir_size(cfg.jobs_dir) / 1024 ** 2, 1) if cfg.jobs_dir.exists() else 0,
            "disk_free_gb": round(free_gb(cfg.data_dir), 1), "disk_total_gb": round(usage.total / 1024 ** 3, 1),
            "jobs": by_status, "users": db.count_users(), "last_cleanup": cleaner.last_report,
            "retention_hours": cfg.retention_hours, "input_retention_hours": cfg.input_retention_hours,
            "concurrent_jobs": cfg.concurrent_jobs, "cpu": os.cpu_count(),
        })

    @app.post("/api/admin/cleanup")
    @admin_required
    def admin_cleanup():
        return jsonify(cleaner.run())

    return app


def serve(host: str = "0.0.0.0", port: int = 7860, threads: int = 16) -> None:
    setup_logging(False)
    cfg = load_config()
    app = create_server_app(cfg)
    db = app.extensions["aivideo"]["db"]
    if db.count_users() == 0:
        log.warning("아직 계정이 없습니다. AIVIDEO_ADMIN_USER/AIVIDEO_ADMIN_PASSWORD 를 설정하거나 "
                    "`python -m aivideo user add <아이디> --admin` 으로 관리자를 만드세요.")
    print(f"\n  JJ AI 영상 서버 v{__version__}  http://{host}:{port}\n  데이터: {cfg.data_dir}\n")
    try:
        from waitress import serve as waitress_serve
    except ImportError:
        log.warning("waitress 미설치 - 개발용 서버로 실행합니다 (pip install waitress 권장)")
        app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)
        return
    waitress_serve(app, host=host, port=port, threads=threads, max_request_body_size=app.config["MAX_CONTENT_LENGTH"],
                   channel_timeout=600, ident="aivideo")
