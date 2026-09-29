import io
import json
import time

import pytest

H = {"X-Requested-With": "aivideo"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import aivideo.web.app as webapp

    webapp.WORKSPACE = tmp_path_factory.mktemp("ws")
    app = webapp.create_app()
    app.config["TESTING"] = True
    return app.test_client()


def wait(client, jid, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{jid}").get_json()
        if j["status"] not in ("queued", "running"):
            return j
        time.sleep(0.5)
    raise AssertionError("job did not finish")


def test_info_previews_and_interpret(client):
    info = client.get("/api/info").get_json()
    assert info["youtube"]["key"] is False and len(info["options"]["styles"]) >= 11
    assert client.get("/").status_code == 200 and client.get("/favicon.ico").status_code == 200
    for path in ("intro/minimal", "chapter/card", "caption/variety", "look/film", "outro/subscribe", "style/travel"):
        r = client.get(f"/api/preview/{path}.jpg?aspect=9:16")
        assert r.status_code == 200 and r.data[:2] == b"\xff\xd8", path
    assert client.get("/api/preview/intro/nope.jpg").status_code == 404
    # state-changing calls need the page's header (no cross-site posts to localhost)
    assert client.post("/api/interpret", json={"request": "3분"}).status_code == 400
    it = client.post("/api/interpret", json={"request": "잔잔하게 3분, 인트로 없이"}, headers=H).get_json()
    assert it["settings"]["duration"] == 180 and it["settings"]["intro"] is False and it["notes"]
    r = client.post("/api/youtube/learn", json={"topic": "여행"}, headers=H)
    assert r.status_code == 400 and "키" in r.get_json()["error"]


def test_settings_store_keys_locally(client):
    from aivideo import userconfig

    r = client.post("/api/settings", json={"anthropic_key": "bad key!"}, headers=H)
    assert r.status_code == 400
    r = client.post("/api/settings", json={"anthropic_key": "sk-ant-test-0123456789abcdef"}, headers=H).get_json()
    assert r["anthropic_key"].startswith("sk-a") and "0123456789" not in r["anthropic_key"]
    assert "sk-ant-test-0123456789abcdef" in userconfig.ENV_PATH.read_text()
    client.post("/api/settings", json={"anthropic_key": ""}, headers=H)
    assert "sk-ant-test" not in userconfig.ENV_PATH.read_text()


def _upload(client, uid, rel, data, mtime=1752300000000):
    return client.put(f"/api/uploads/{uid}/file?path={rel}&size={len(data)}&mtime={mtime}", data=data,
                      headers=H, content_type="application/octet-stream")


def test_folder_upload_job_remix_and_delete(client, media_dir):
    import aivideo.web.app as webapp

    names = ["IMG_0000.jpg", "IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg", "clip_landscape.mp4"]
    assert client.post("/api/uploads").status_code == 400                                   # no header
    uid = client.post("/api/uploads", headers=H).get_json()["id"]
    for k, n in enumerate(names):
        rel = f"제주 여행/{'1일차 공항' if k < 3 else '2일차 바다'}/{n}"
        r = _upload(client, uid, rel, (media_dir / n).read_bytes())
        assert r.status_code == 200 and r.get_json()["ok"], r.get_json()
    # a retried file that already arrived is not written again; a cut-off one is rejected
    again = _upload(client, uid, f"제주 여행/1일차 공항/{names[0]}", (media_dir / names[0]).read_bytes())
    assert again.get_json().get("skipped")
    short = client.put(f"/api/uploads/{uid}/file?path=x/cut.jpg&size=999999", data=b"\xff\xd8abc", headers=H,
                       content_type="application/octet-stream")
    assert short.status_code == 400 and not list((webapp.WORKSPACE / "uploads" / uid).rglob("cut.jpg*"))
    assert _upload(client, uid, "../../evil.jpg", b"x").status_code == 200                  # stays inside
    assert not (webapp.WORKSPACE / "evil.jpg").exists()
    (webapp.WORKSPACE / "uploads" / uid / "media" / "evil.jpg").unlink()
    assert _upload(client, uid, "notes.txt", b"x").status_code == 415
    state = client.get(f"/api/uploads/{uid}").get_json()
    assert len(state["files"]) == len(names)
    opts = {"quality": "draft", "duration": 14, "request": "잔잔하게, 자막 크게", "style": "evil'; DROP", "look": "film",
            "youtube": False}
    r = client.post("/api/jobs", json={"options": opts, "upload": uid}, headers=H)
    assert r.status_code == 200, r.get_json()
    jid = r.get_json()["id"]
    job = wait(client, jid)
    assert job["status"] == "done", job["error"]
    assert job["options"]["style"] == "auto" and job["options"]["look"] == "film"
    res = job["result"]
    assert res["title"] == "제주 여행"                      # shared top folder name -> title
    assert res["request"]["notes"] and "video" in res["files"] and "thumbnail" in res["files"]
    assert res["package"]["titles"] and res["package"]["tags"]
    v = client.get(f"/api/jobs/{jid}/files/video", headers={"Range": "bytes=0-99"})
    assert v.status_code == 206 and len(v.data) == 100
    assert client.get(f"/api/jobs/{jid}/files/../../etc").status_code == 404
    r = client.post(f"/api/jobs/{jid}/remix", json={"quality": "draft", "duration": 10, "style": "camcorder"}, headers=H)
    rid = r.get_json()["id"]
    remixed = wait(client, rid)
    assert remixed["status"] == "done" and remixed["result"]["style"] == "camcorder"
    assert client.delete(f"/api/jobs/{rid}", headers=H).status_code == 200
    assert client.get(f"/api/jobs/{rid}").status_code == 404
    up = webapp.WORKSPACE / "uploads" / uid
    assert up.exists()                                       # the first video still uses the upload
    assert client.delete(f"/api/jobs/{jid}", headers=H).status_code == 200
    assert not up.exists()


def test_local_folder_is_read_in_place_and_never_deleted(client, media_dir, tmp_path):
    import shutil

    import aivideo.web.app as webapp

    trip = tmp_path / "후쿠오카 여행"
    for k, n in enumerate(["IMG_0000.jpg", "IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg"]):
        d = trip / ("1일차" if k < 2 else "2일차")
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(media_dir / n, d / n)
    (trip / "memo.txt").write_text("not media")
    before = sorted(str(p) for p in trip.rglob("*"))
    assert client.post("/api/local/scan", json={"paths": [str(trip)]}).status_code == 400   # no header
    r = client.post("/api/local/scan", json={"paths": [f'"{trip}"']}, headers=H).get_json()   # pasted with quotes
    src = r["sources"][0]
    assert src["images"] == 4 and src["videos"] == 0 and [f["name"] for f in src["folders"]] == ["1일차", "2일차"]
    bad = client.post("/api/local/scan", json={"paths": [str(tmp_path / "없는 폴더")]}, headers=H)
    assert bad.status_code == 400 and "찾을 수 없는" in bad.get_json()["error"]
    r = client.post("/api/jobs", json={"options": {"quality": "draft", "duration": 10, "youtube": False},
                                       "local": [str(trip)]}, headers=H)
    assert r.status_code == 200, r.get_json()
    jid = r.get_json()["id"]
    job = wait(client, jid)
    assert job["status"] == "done", job["error"] and job["source"] == "local"
    assert job["result"]["title"] == "후쿠오카 여행"
    assert not (webapp.WORKSPACE / "uploads").exists() or not any(
        (webapp.WORKSPACE / "uploads").glob("*/media/*/IMG_0000.jpg"))                     # nothing copied
    assert client.delete(f"/api/jobs/{jid}", headers=H).status_code == 200
    assert sorted(str(p) for p in trip.rglob("*")) == before                                # the user's folder is untouched


def test_many_files_and_foreign_host(client):
    uid = client.post("/api/uploads", headers=H).get_json()["id"]
    for k in range(1100):              # the old single-request upload stopped at 1000 files
        assert _upload(client, uid, f"trip/p{k:04d}.jpg", b"\xff\xd8" + bytes(64)).status_code == 200
    assert len(client.get(f"/api/uploads/{uid}").get_json()["files"]) == 1100
    assert client.get("/api/info", headers={"Host": "evil.example:7860"}).status_code == 403
    assert client.get("/api/info", headers={"Host": "127.0.0.1:7860"}).status_code == 200


def test_native_picker_cancel_and_errors(client, monkeypatch, media_dir):
    import aivideo.web.app as webapp

    compile(webapp._TK_DIALOG, "dialog", "exec")

    def broken(mode):
        raise RuntimeError("no display")

    monkeypatch.setattr(webapp, "native_pick", broken)
    r = client.post("/api/local/pick", json={"mode": "folder"}, headers=H)
    assert r.status_code == 501 and "경로" in r.get_json()["error"]
    monkeypatch.setattr(webapp, "native_pick", lambda mode: [])                     # dialog cancelled
    assert client.post("/api/local/pick", json={"mode": "files"}, headers=H).get_json()["paths"] == []
    monkeypatch.setattr(webapp, "native_pick", lambda mode: [str(media_dir)])
    r = client.post("/api/local/pick", json={"mode": "folder"}, headers=H).get_json()
    assert r["paths"] == [str(media_dir.resolve())] and r["total"]["images"] >= 6 and r["total"]["videos"] >= 1
