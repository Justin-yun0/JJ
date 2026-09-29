"""Accounts, sessions, login throttling and CSRF protection."""
from __future__ import annotations

import re
import threading
import time
from functools import wraps

from flask import g, jsonify, request, session
from werkzeug.security import check_password_hash, generate_password_hash

from .db import DB

USERNAME_RE = re.compile(r"^[\w가-힣.\-]{2,32}$")
MIN_PASSWORD = 8


def hash_password(pw: str) -> str:
    return generate_password_hash(pw)


def validate_username(name: str) -> str | None:
    if not USERNAME_RE.match(name or ""):
        return "아이디는 2~32자의 한글, 영문, 숫자, . - _ 만 사용할 수 있습니다."
    return None


def validate_password(pw: str) -> str | None:
    if len(pw or "") < MIN_PASSWORD:
        return f"비밀번호는 {MIN_PASSWORD}자 이상이어야 합니다."
    return None


class LoginThrottle:
    """At most ``limit`` failed attempts per (ip, username) and per ip within ``window`` seconds."""

    def __init__(self, limit: int = 5, window: float = 600.0, ip_limit: int = 30):
        self.limit, self.window, self.ip_limit = limit, window, ip_limit
        self._fail: dict[tuple, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key) -> list[float]:
        now = time.time()
        hits = [t for t in self._fail.get(key, []) if now - t < self.window]
        self._fail[key] = hits
        return hits

    def blocked(self, ip: str, user: str) -> bool:
        with self._lock:
            return len(self._recent((ip, user.lower()))) >= self.limit or len(self._recent((ip,))) >= self.ip_limit

    def failed(self, ip: str, user: str) -> None:
        with self._lock:
            now = time.time()
            self._fail.setdefault((ip, user.lower()), []).append(now)
            self._fail.setdefault((ip,), []).append(now)

    def succeeded(self, ip: str, user: str) -> None:
        with self._lock:
            self._fail.pop((ip, user.lower()), None)


def current_user(db: DB) -> dict | None:
    uid = session.get("uid")
    if not uid:
        return None
    user = db.user_by_id(int(uid))
    if user is None or session.get("pw") != user["password_hash"][-12:]:
        # deleted user or password changed elsewhere -> force re-login
        session.clear()
        return None
    return user


def login_user(user: dict, remember: bool) -> None:
    session.clear()
    session["uid"] = user["id"]
    session["pw"] = user["password_hash"][-12:]
    session.permanent = bool(remember)


def require_login(db: DB, admin: bool = False):
    def deco(fn):
        @wraps(fn)
        def wrapper(*a, **kw):
            user = current_user(db)
            if user is None:
                return jsonify({"error": "로그인이 필요합니다.", "login": True}), 401
            if admin and not user["is_admin"]:
                return jsonify({"error": "관리자만 사용할 수 있습니다."}), 403
            g.user = user
            return fn(*a, **kw)
        return wrapper
    return deco


def csrf_ok() -> bool:
    """State-changing API calls must carry a custom header, which cross-site forms cannot send."""
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return True
    return request.headers.get("X-Requested-With") == "aivideo"


def ensure_admin(db: DB, username: str, password: str, log=None) -> None:
    """Create the bootstrap admin from the environment when the user table is empty."""
    if db.count_users() > 0 or not username:
        return
    if validate_username(username) or validate_password(password):
        if log:
            log.error("AIVIDEO_ADMIN_USER / AIVIDEO_ADMIN_PASSWORD 값이 올바르지 않습니다 (비밀번호 8자 이상).")
        return
    db.create_user(username, hash_password(password), True)
    if log:
        log.info("관리자 계정을 만들었습니다: %s", username)
