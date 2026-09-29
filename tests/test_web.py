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


def test_folder_upload_job_remix_and_delete(client, media_dir):
    names = ["IMG_0000.jpg", "IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg", "clip_landscape.mp4"]
    data = {"files": [(io.BytesIO((media_dir / n).read_bytes()), n) for n in names],
            "paths": json.dumps([f"제주 여행/{'1일차 공항' if k < 3 else '2일차 바다'}/{n}" for k, n in enumerate(names)]),
            "mtimes": json.dumps([1752300000000] * len(names)),
            "options": json.dumps({"quality": "draft", "duration": 14, "request": "잔잔하게, 자막 크게",
                                   "style": "evil'; DROP", "look": "film", "youtube": False})}
    assert client.post("/api/jobs", data=data, content_type="multipart/form-data").status_code == 400   # no header
    data["files"] = [(io.BytesIO((media_dir / n).read_bytes()), n) for n in names]
    r = client.post("/api/jobs", data=data, headers=H, content_type="multipart/form-data")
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
