"""SQLite storage for users and jobs (stdlib only, WAL mode, thread-safe)."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    is_admin INTEGER NOT NULL DEFAULT 0,
    created REAL NOT NULL,
    last_login REAL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    stage TEXT NOT NULL DEFAULT '',
    message TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    options TEXT NOT NULL DEFAULT '{}',
    result TEXT NOT NULL DEFAULT '{}',
    title TEXT NOT NULL DEFAULT '',
    media_count INTEGER NOT NULL DEFAULT 0,
    upload_bytes INTEGER NOT NULL DEFAULT 0,
    inputs_deleted INTEGER NOT NULL DEFAULT 0,
    parent TEXT,
    created REAL NOT NULL,
    started REAL,
    finished REAL
);
CREATE INDEX IF NOT EXISTS jobs_user ON jobs(user_id, created);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
"""

JOB_JSON = ("options", "result")


class DB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def execute(self, sql: str, args=()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, args)
            self._conn.commit()
            return cur

    def one(self, sql: str, args=()) -> dict | None:
        with self._lock:
            row = self._conn.execute(sql, args).fetchone()
        return dict(row) if row else None

    def all(self, sql: str, args=()) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    # ---------------------------------------------------------------- users
    def create_user(self, username: str, password_hash: str, is_admin: bool = False) -> int:
        cur = self.execute("INSERT INTO users (username, password_hash, is_admin, created) VALUES (?, ?, ?, ?)",
                           (username, password_hash, int(is_admin), time.time()))
        return int(cur.lastrowid)

    def user_by_name(self, username: str) -> dict | None:
        return self.one("SELECT * FROM users WHERE username = ?", (username,))

    def user_by_id(self, uid: int) -> dict | None:
        return self.one("SELECT * FROM users WHERE id = ?", (uid,))

    def users(self) -> list[dict]:
        return self.all("""SELECT u.id, u.username, u.is_admin, u.created, u.last_login,
                                  (SELECT COUNT(*) FROM jobs j WHERE j.user_id = u.id) AS jobs
                           FROM users u ORDER BY u.username""")

    def count_users(self) -> int:
        return int(self.one("SELECT COUNT(*) AS n FROM users")["n"])

    def set_password(self, uid: int, password_hash: str) -> None:
        self.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, uid))

    def touch_login(self, uid: int) -> None:
        self.execute("UPDATE users SET last_login = ? WHERE id = ?", (time.time(), uid))

    def delete_user(self, uid: int) -> None:
        self.execute("DELETE FROM users WHERE id = ?", (uid,))

    # ---------------------------------------------------------------- jobs
    @staticmethod
    def _decode(row: dict | None) -> dict | None:
        if row is None:
            return None
        for k in JOB_JSON:
            try:
                row[k] = json.loads(row.get(k) or "{}")
            except json.JSONDecodeError:
                row[k] = {}
        return row

    def create_job(self, job_id: str, user_id: int, status: str = "uploading", parent: str | None = None) -> None:
        self.execute("INSERT INTO jobs (id, user_id, status, created, parent) VALUES (?, ?, ?, ?, ?)",
                     (job_id, user_id, status, time.time(), parent))

    def job(self, job_id: str) -> dict | None:
        return self._decode(self.one("SELECT * FROM jobs WHERE id = ?", (job_id,)))

    def jobs_for(self, user_id: int, limit: int = 50) -> list[dict]:
        rows = self.all("SELECT * FROM jobs WHERE user_id = ? AND status != 'uploading' ORDER BY created DESC LIMIT ?",
                        (user_id, limit))
        return [self._decode(r) for r in rows]

    def jobs_with_status(self, *statuses: str) -> list[dict]:
        marks = ",".join("?" * len(statuses))
        return [self._decode(r) for r in self.all(f"SELECT * FROM jobs WHERE status IN ({marks}) ORDER BY created",
                                                  statuses)]

    def active_count(self, user_id: int) -> int:
        return int(self.one("SELECT COUNT(*) AS n FROM jobs WHERE user_id = ? AND status IN ('queued', 'running')",
                            (user_id,))["n"])

    def update_job(self, job_id: str, **fields) -> None:
        if not fields:
            return
        for k in JOB_JSON:
            if k in fields and not isinstance(fields[k], str):
                fields[k] = json.dumps(fields[k], ensure_ascii=False)
        cols = ", ".join(f"{k} = ?" for k in fields)
        self.execute(f"UPDATE jobs SET {cols} WHERE id = ?", (*fields.values(), job_id))

    def delete_job(self, job_id: str) -> None:
        self.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    def all_jobs(self) -> list[dict]:
        return [self._decode(r) for r in self.all("SELECT * FROM jobs ORDER BY created")]
