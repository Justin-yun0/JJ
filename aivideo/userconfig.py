"""Local, single-user settings: API keys live in a ``.env`` file next to the program.

The file is listed in ``.gitignore`` so keys are never committed. Values already present in the
environment win over the file, so ``set YOUTUBE_API_KEY=...`` still works for one-off runs.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from .utils import ROOT_DIR

ENV_PATH = Path(os.environ.get("AIVIDEO_ENV_FILE", ROOT_DIR / ".env"))
KNOWN_KEYS = ("YOUTUBE_API_KEY", "ANTHROPIC_API_KEY")
_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
_loaded: dict[str, str] = {}


def _parse(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        val = m.group(2)
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        out[m.group(1)] = val
    return out


def load_env(path: Path | None = None) -> dict[str, str]:
    """Read the .env file into ``os.environ`` (without overriding variables that are already set)."""
    path = Path(path or ENV_PATH)
    try:
        values = _parse(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError):
        return {}
    for k, v in values.items():
        if v and (k not in os.environ or os.environ.get(k) == _loaded.get(k)):
            os.environ[k] = v
            _loaded[k] = v
    return values


def get_key(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def set_key(name: str, value: str, path: Path | None = None) -> None:
    """Store (or remove, when empty) a key in the .env file and the current process."""
    path = Path(path or ENV_PATH)
    value = (value or "").strip()
    if any(c in value for c in "\r\n"):
        raise ValueError("키에 줄바꿈이 들어갈 수 없습니다.")
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        lines = ["# JJ AI 영상 스튜디오 - 내 컴퓨터 전용 설정 (이 파일은 Git에 올라가지 않습니다)"]
    out, done = [], False
    for line in lines:
        m = _LINE.match(line)
        if m and m.group(1) == name:
            if value and not done:
                out.append(f"{name}={value}")
            done = True
            continue
        out.append(line)
    if value and not done:
        out.append(f"{name}={value}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:  # pragma: no cover - Windows / exotic filesystems
        pass
    if value:
        os.environ[name] = value
        _loaded[name] = value
    else:
        os.environ.pop(name, None)
        _loaded.pop(name, None)


def mask(value: str) -> str:
    value = value or ""
    if len(value) <= 8:
        return "•" * len(value)
    return value[:4] + "•" * 6 + value[-4:]
