"""Automatic storage cleanup for the server edition.

Every ``AIVIDEO_CLEANUP_MINUTES`` it:
  1. deletes finished jobs (and their files) older than ``AIVIDEO_RETENTION_HOURS``
  2. deletes the uploaded originals of finished jobs older than ``AIVIDEO_INPUT_RETENTION_HOURS``
     (the finished video stays downloadable; only "remix" needs the originals)
  3. deletes abandoned uploads (drafts) older than ``AIVIDEO_DRAFT_HOURS``
  4. removes folders on disk that no job refers to and stale render temp folders
  5. prunes the analysis/transcript caches
  6. if free disk space is below ``AIVIDEO_MIN_FREE_GB``, deletes the oldest finished jobs first
"""
from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

from ..utils import log
from .config import ServerConfig
from .db import DB
from .jobs import JobRunner

FINISHED = ("done", "error", "cancelled")


def dir_size(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1024 ** 3


class Cleaner:
    def __init__(self, db: DB, cfg: ServerConfig, runner: JobRunner):
        self.db, self.cfg, self.runner = db, cfg, runner
        self.last_report: dict = {}
        self._lock = threading.Lock()

    def start(self):
        threading.Thread(target=self._loop, name="cleanup", daemon=True).start()

    def _loop(self):
        time.sleep(20)
        while True:
            try:
                self.run()
            except Exception as exc:  # never let cleanup kill the server
                log.error("정리 작업 실패: %s", exc)
            time.sleep(max(60.0, self.cfg.cleanup_minutes * 60))

    def run(self, now: float | None = None) -> dict:
        with self._lock:
            now = now or time.time()
            cfg = self.cfg
            report = {"jobs_deleted": 0, "inputs_deleted": 0, "drafts_deleted": 0, "orphans_deleted": 0,
                      "cache_files_deleted": 0, "disk_guard_deleted": 0}
            jobs = self.db.all_jobs()
            known = set()
            for job in jobs:
                jid = job["id"]
                known.add(jid)
                age_ref = job.get("finished") or job["created"]
                if job["status"] in FINISHED and now - age_ref > cfg.retention_hours * 3600:
                    self.runner.delete(jid)
                    report["jobs_deleted"] += 1
                    continue
                if job["status"] == "uploading" and now - job["created"] > cfg.draft_hours * 3600:
                    self.runner.delete(jid)
                    report["drafts_deleted"] += 1
                    continue
                if (job["status"] in FINISHED and not job["inputs_deleted"]
                        and now - age_ref > cfg.input_retention_hours * 3600):
                    shutil.rmtree(self.runner.media_dir(jid), ignore_errors=True)
                    music = self.runner.music_file(jid)
                    if music:
                        music.unlink(missing_ok=True)
                    self.db.update_job(jid, inputs_deleted=1)
                    report["inputs_deleted"] += 1
                # render temp folders left behind by a crash
                out = self.runner.out_dir(jid)
                if out.exists() and job["status"] != "running":
                    for tmp in out.glob("aivideo_*"):
                        shutil.rmtree(tmp, ignore_errors=True)
            if cfg.jobs_dir.exists():
                for folder in cfg.jobs_dir.iterdir():
                    if folder.is_dir() and folder.name not in known and now - folder.stat().st_mtime > 3600:
                        shutil.rmtree(folder, ignore_errors=True)
                        report["orphans_deleted"] += 1
            for sub in ("analysis", "transcripts"):
                d = cfg.cache_dir / sub
                if d.exists():
                    for f in d.glob("*.json"):
                        try:
                            if now - f.stat().st_mtime > 14 * 86400:
                                f.unlink()
                                report["cache_files_deleted"] += 1
                        except OSError:
                            pass
            # disk guard: oldest finished jobs go first
            if cfg.min_free_gb > 0 and cfg.jobs_dir.exists():
                finished = sorted((j for j in self.db.all_jobs() if j["status"] in FINISHED),
                                  key=lambda j: j.get("finished") or j["created"])
                while finished and free_gb(cfg.jobs_dir) < cfg.min_free_gb:
                    self.runner.delete(finished.pop(0)["id"])
                    report["disk_guard_deleted"] += 1
            report["free_gb"] = round(free_gb(cfg.data_dir), 1)
            report["time"] = now
            self.last_report = report
            if any(v for k, v in report.items() if k.endswith("deleted")):
                log.info("자동 정리: %s", report)
            return report
