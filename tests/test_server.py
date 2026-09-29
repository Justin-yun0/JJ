import io
import time
from pathlib import Path

import pytest

from aivideo.server.app import create_server_app
from aivideo.server.config import ServerConfig

H = {"X-Requested-With": "aivideo"}


def make_cfg(tmp: Path, **kw) -> ServerConfig:
    base = dict(data_dir=tmp, secret_key="test-secret", admin_user="admin", admin_password="admin-pass-123",
                signup_code="JJCODE", retention_hours=72, input_retention_hours=24, draft_hours=6, min_free_gb=0,
                cleanup_minutes=30, max_upload_mb=512, max_files=50, max_active_jobs_per_user=2, concurrent_jobs=1,
                behind_proxy=False, secure_cookies="0", session_days=30, default_quality="draft")
    base.update(kw)
    return ServerConfig(**base)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    app = create_server_app(make_cfg(tmp_path_factory.mktemp("srv")), start_background=False)
    app.config["TESTING"] = True
    return app


def login(client, user="admin", pw="admin-pass-123"):
    return client.post("/api/login", json={"username": user, "password": pw, "remember": True}, headers=H)


def wait_job(client, jid, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{jid}").get_json()
        if j["status"] not in ("queued", "running"):
            return j
        time.sleep(0.5)
    raise AssertionError("job did not finish")


def test_shell_and_pwa_assets(server):
    c = server.test_client()
    assert c.get("/").status_code == 200
    man = c.get("/manifest.webmanifest")
    assert man.status_code == 200 and b"share_target" in man.data
    sw = c.get("/sw.js")
    assert sw.status_code == 200 and sw.headers["Service-Worker-Allowed"] == "/"
    assert c.get("/static/app.js").status_code == 200
    assert c.get("/static/icons/icon-512.png").status_code == 200
    assert c.get("/healthz").get_json()["ok"]
    assert "frame-ancestors 'none'" in c.get("/").headers["Content-Security-Policy"]


def test_auth_required_csrf_and_throttle(server):
    c = server.test_client()
    assert c.get("/api/me").get_json()["user"] is None
    assert c.get("/api/jobs").status_code == 401
    # state-changing calls without the custom header are rejected (CSRF)
    assert c.post("/api/login", json={"username": "admin", "password": "admin-pass-123"}).status_code == 400
    for _ in range(5):
        assert login(c, "ghost", "wrong-password").status_code == 401
    assert login(c, "ghost", "wrong-password").status_code == 429
    r = login(c)
    assert r.status_code == 200 and r.get_json()["user"]["is_admin"]


def test_signup_with_invite_code(server):
    c = server.test_client()
    bad = c.post("/api/signup", json={"code": "nope", "username": "친구1", "password": "friend-pass-1"}, headers=H)
    assert bad.status_code == 403
    ok = c.post("/api/signup", json={"code": "JJCODE", "username": "친구1", "password": "friend-pass-1"}, headers=H)
    assert ok.status_code == 200
    assert c.get("/api/me").get_json()["user"]["username"] == "친구1"
    dup = server.test_client().post("/api/signup", json={"code": "JJCODE", "username": "친구1", "password": "x" * 9},
                                    headers=H)
    assert dup.status_code == 409


def _upload(c, jid, media_dir: Path, names):
    for n in names:
        p = media_dir / n
        data = {"file": (io.BytesIO(p.read_bytes()), n), "taken": str(int(time.time() * 1000) - 86400000)}
        r = c.post(f"/api/jobs/{jid}/files", data=data, headers=H, content_type="multipart/form-data")
        assert r.status_code == 200, r.get_json()


def test_full_job_flow_isolation_remix_and_delete(server, media_dir):
    admin = server.test_client()
    assert login(admin).status_code == 200
    assert admin.post("/api/admin/users", json={"username": "user2", "password": "user2-pass-1"}, headers=H).status_code == 200
    other = server.test_client()
    assert login(other, "user2", "user2-pass-1").status_code == 200
    assert other.get("/api/admin/users").status_code == 403

    jid = admin.post("/api/jobs", json={}, headers=H).get_json()["id"]
    bad = admin.post(f"/api/jobs/{jid}/files", data={"file": (io.BytesIO(b"x"), "evil.exe")}, headers=H,
                     content_type="multipart/form-data")
    assert bad.status_code == 400
    _upload(admin, jid, media_dir, ["IMG_0000.jpg", "IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg", "clip_landscape.mp4"])
    start = admin.post(f"/api/jobs/{jid}/start", json={"aspect": "9:16", "duration": 12, "quality": "draft",
                                                       "title": "테스트 영상", "style": "evil'; DROP"}, headers=H)
    assert start.status_code == 200
    assert start.get_json()["options"]["style"] == "auto"       # unknown values are sanitised
    # other users can neither see nor touch the job
    assert other.get(f"/api/jobs/{jid}").status_code == 404
    assert other.delete(f"/api/jobs/{jid}", headers=H).status_code == 404
    job = wait_job(admin, jid)
    assert job["status"] == "done", job
    assert job["title"] == "테스트 영상" and "video" in job["files"] and job["can_remix"]
    video = admin.get(f"/api/jobs/{jid}/file/video", headers={"Range": "bytes=0-99"})
    assert video.status_code == 206 and len(video.data) == 100
    dl = admin.get(f"/api/jobs/{jid}/file/video?download=1")
    assert dl.status_code == 200 and "attachment" in dl.headers["Content-Disposition"]
    assert admin.get(f"/api/jobs/{jid}/file/thumbnail").status_code == 200
    assert other.get(f"/api/jobs/{jid}/file/video").status_code == 404
    assert [j["id"] for j in admin.get("/api/jobs").get_json()] == [jid]
    assert other.get("/api/jobs").get_json() == []

    # remix: same media, new style, no re-upload
    r = admin.post(f"/api/jobs/{jid}/remix", json={"style": "cinematic", "aspect": "16:9"}, headers=H)
    assert r.status_code == 200
    rid = r.get_json()["id"]
    remixed = wait_job(admin, rid)
    assert remixed["status"] == "done" and remixed["result"]["style"] == "cinematic"

    # delete removes files and the record
    folder = server.extensions["aivideo"]["runner"].folder(rid)
    assert folder.exists()
    assert admin.delete(f"/api/jobs/{rid}", headers=H).status_code == 200
    assert not folder.exists()
    assert admin.get(f"/api/jobs/{rid}").status_code == 404


def test_cancel_running_job(server, media_dir):
    c = server.test_client()
    login(c)
    jid = c.post("/api/jobs", json={}, headers=H).get_json()["id"]
    _upload(c, jid, media_dir, ["IMG_0000.jpg", "IMG_0001.jpg", "clip_landscape.mp4"])
    c.post(f"/api/jobs/{jid}/start", json={"quality": "draft", "duration": 30}, headers=H)
    for _ in range(200):
        if c.get(f"/api/jobs/{jid}").get_json()["status"] == "running":
            break
        time.sleep(0.05)
    c.post(f"/api/jobs/{jid}/cancel", headers=H)
    assert wait_job(c, jid)["status"] == "cancelled"


def test_cleanup_rules(tmp_path, media_dir):
    app = create_server_app(make_cfg(tmp_path, retention_hours=10, input_retention_hours=2, draft_hours=1),
                            start_background=False)
    ext = app.extensions["aivideo"]
    db, runner, cleaner = ext["db"], ext["runner"], ext["cleaner"]
    uid = db.user_by_name("admin")["id"]
    now = time.time()
    old_done = runner.create_draft(uid)
    mid_done = runner.create_draft(uid)
    draft = runner.create_draft(uid)
    for jid in (old_done, mid_done):
        (runner.media_dir(jid) / "a.jpg").write_bytes(b"x")
        db.update_job(jid, status="done", finished=now - 3600 * (11 if jid == old_done else 3))
    db.update_job(draft, created=now - 7200)
    orphan = runner.cfg.jobs_dir / "stray"
    orphan.mkdir()
    import os

    os.utime(orphan, (now - 7200, now - 7200))
    report = cleaner.run(now)
    assert report["jobs_deleted"] == 1 and db.job(old_done) is None and not runner.folder(old_done).exists()
    assert report["inputs_deleted"] == 1 and db.job(mid_done)["inputs_deleted"] == 1
    assert not runner.media_dir(mid_done).exists() and runner.out_dir(mid_done).exists()
    assert report["drafts_deleted"] == 1 and db.job(draft) is None
    assert report["orphans_deleted"] == 1 and not orphan.exists()
    c = app.test_client()
    login(c)
    r = c.post(f"/api/jobs/{mid_done}/remix", json={}, headers=H)
    assert r.status_code == 410                       # originals are gone -> remix explains why


def test_password_change_invalidates_other_sessions(tmp_path):
    app = create_server_app(make_cfg(tmp_path), start_background=False)
    a, b = app.test_client(), app.test_client()
    login(a)
    login(b)
    assert a.post("/api/password", json={"current": "admin-pass-123", "new": "new-pass-456"}, headers=H).status_code == 200
    assert a.get("/api/jobs").status_code == 200      # the session that changed it stays logged in
    assert b.get("/api/jobs").status_code == 401      # other devices must log in again
    assert login(b, "admin", "new-pass-456").status_code == 200
