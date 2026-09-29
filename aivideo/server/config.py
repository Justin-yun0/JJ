"""Server configuration from environment variables (see .env.example)."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class ServerConfig:
    data_dir: Path
    secret_key: str
    admin_user: str
    admin_password: str
    signup_code: str
    retention_hours: float
    input_retention_hours: float
    draft_hours: float
    min_free_gb: float
    cleanup_minutes: float
    max_upload_mb: int
    max_files: int
    max_active_jobs_per_user: int
    concurrent_jobs: int
    behind_proxy: bool
    secure_cookies: str          # auto | 1 | 0
    session_days: int
    default_quality: str

    @property
    def db_path(self) -> Path:
        return self.data_dir / "aivideo.db"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"


def load_config() -> ServerConfig:
    data = Path(os.environ.get("AIVIDEO_DATA", Path.cwd() / "server_data")).expanduser().resolve()
    data.mkdir(parents=True, exist_ok=True)
    secret = os.environ.get("AIVIDEO_SECRET_KEY", "")
    if not secret:
        key_file = data / "secret_key"
        if key_file.exists():
            secret = key_file.read_text().strip()
        else:
            secret = secrets.token_urlsafe(48)
            key_file.write_text(secret)
            try:
                os.chmod(key_file, 0o600)
            except OSError:
                pass
    return ServerConfig(
        data_dir=data,
        secret_key=secret,
        admin_user=os.environ.get("AIVIDEO_ADMIN_USER", "").strip(),
        admin_password=os.environ.get("AIVIDEO_ADMIN_PASSWORD", ""),
        signup_code=os.environ.get("AIVIDEO_SIGNUP_CODE", "").strip(),
        retention_hours=_float("AIVIDEO_RETENTION_HOURS", 72),
        input_retention_hours=_float("AIVIDEO_INPUT_RETENTION_HOURS", 24),
        draft_hours=_float("AIVIDEO_DRAFT_HOURS", 6),
        min_free_gb=_float("AIVIDEO_MIN_FREE_GB", 5),
        cleanup_minutes=_float("AIVIDEO_CLEANUP_MINUTES", 30),
        max_upload_mb=_int("AIVIDEO_MAX_UPLOAD_MB", 4096),
        max_files=_int("AIVIDEO_MAX_FILES", 200),
        max_active_jobs_per_user=_int("AIVIDEO_MAX_ACTIVE_JOBS", 2),
        concurrent_jobs=max(1, _int("AIVIDEO_CONCURRENT_JOBS", 1)),
        behind_proxy=_bool("AIVIDEO_BEHIND_PROXY", False),
        secure_cookies=os.environ.get("AIVIDEO_SECURE_COOKIES", "auto").strip().lower(),
        session_days=_int("AIVIDEO_SESSION_DAYS", 30),
        default_quality=os.environ.get("AIVIDEO_DEFAULT_QUALITY", "standard"),
    )
