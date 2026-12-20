"""Exercise the viewer with real JPEGs on an ephemeral loopback port, without Isaac Sim."""

import hashlib
import json
import os
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from threading import Thread

import pytest
from PIL import Image


@pytest.fixture
def server(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from cup_view import server

    return server


def jpeg(color):
    buf = BytesIO()
    Image.new("RGB", (32, 24), color).save(buf, "JPEG")
    return buf.getvalue()


def publish(path, data, mtime=None):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    if mtime is not None:
        os.utime(tmp, (mtime, mtime))
    tmp.replace(path)


@pytest.fixture
def viewer(tmp_path, server):
    path = tmp_path / "current.jpg"
    with server.ViewerServer(path, port=0) as httpd:
        thread = Thread(target=httpd.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield httpd.server_address, path
        finally:
            httpd.shutdown()
            thread.join(timeout=2)


@contextmanager
def get(address, route, **headers):
    conn = HTTPConnection(*address, timeout=3)
    try:
        conn.request("GET", route, headers=headers)
        with conn.getresponse() as response:
            yield response
    finally:
        conn.close()


def status(address):
    with get(address, "/status.json") as response:
        assert response.status == 200
        assert "no-store" in response.getheader("Cache-Control")
        data = json.load(response)
        assert data["service"] == "cup-view"
        return data


def part(response):
    assert response.readline() == b"--cupframe\r\n"
    assert response.readline() == b"Content-Type: image/jpeg\r\n"
    size = int(response.readline().split(b":")[1])
    assert response.readline() == b"\r\n"
    data = response.read(size)
    assert response.read(2) == b"\r\n"
    return data


def test_default_and_override(monkeypatch, tmp_path, server):
    monkeypatch.delenv("CUP_LIVE_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    assert (
        server.live_path()
        == Path(__file__).resolve().parents[1] / "outputs/live/current.jpg"
    )
    monkeypatch.setenv("CUP_LIVE_PATH", "other.jpg")
    assert server.live_path() == tmp_path / "other.jpg"
    assert server.PORT == 8765


def test_loopback_and_routes(viewer):
    address, path = viewer
    assert address[0] == "127.0.0.1"
    with get(address, "/") as response:
        assert response.status == 200
        page = response.read()
        assert b"/stream.mjpg" in page and b"/status.json" in page
        assert str(path).encode() not in page
    with get(address, "/../../README.md") as response:
        assert response.status == 404
    with get(address, "/status.json", Host="example.org") as response:
        assert response.status == 403


def test_optional_plain_text_controller(viewer):
    address, path = viewer
    publish(path, jpeg("blue"))
    assert status(address)["controller"] == ""
    label = path.with_suffix(".txt")
    label.write_text("State machine | test-run\n")
    assert status(address)["controller"] == "State machine | test-run"
    label.write_text("ACT | <test>\nignore this line")
    assert status(address)["controller"] == "ACT | <test>"
    with get(address, "/") as response:
        page = response.read()
        assert b"label.textContent = data.controller" in page
        assert b"innerHTML" not in page
    label.unlink()
    assert status(address)["controller"] == ""


@pytest.mark.parametrize(
    ("data", "age", "state"),
    [
        (None, 0, "waiting"),
        (b"\xff\xd8partial", 0, "invalid"),
        (jpeg("blue"), 60, "stale"),
        (jpeg("blue"), -60, "invalid"),
    ],
)
def test_unavailable_then_recovery(viewer, data, age, state):
    address, path = viewer
    if data is not None:
        publish(path, data, time.time() - age)
    info = status(address)
    assert info["state"] == state
    if age > 0:
        assert info["age_s"] >= age
    for route in ("/current.jpg", "/stream.mjpg"):
        with get(address, route) as response:
            assert response.status == 503
            assert response.getheader("Retry-After") == "1"
            assert response.read() != data
    frame = jpeg("pink")
    publish(path, frame)
    assert status(address)["state"] == "live"
    with get(address, "/current.jpg") as response:
        assert response.status == 200
        assert response.getheader("Content-Type") == "image/jpeg"
        assert response.read() == frame


def test_atomic_replacement_stream_and_reconnect(viewer):
    address, path = viewer
    first, second = jpeg("blue"), jpeg("pink")
    now = time.time()
    publish(path, first, now)
    with get(address, "/stream.mjpg?retry=1") as response:
        assert response.status == 200
        assert (
            response.getheader("Content-Type")
            == "multipart/x-mixed-replace; boundary=cupframe"
        )
        assert part(response) == first
        assert status(address)["state"] == "live"
        # Simulate a slow writer and a file system with coarse time resolution.
        path.with_suffix(".tmp").write_bytes(second[:20])
        time.sleep(0.15)
        publish(path, second, now)
        assert part(response) == second
        os.utime(path, (now - 60, now - 60))
        assert response.read() == b"--cupframe--\r\n"
    assert status(address)["state"] == "stale"
    publish(path, first)
    with get(address, "/stream.mjpg") as response:
        assert part(response) == first
    # The browser closed its stream mid-response. Another connection must work.
    publish(path, second)
    with get(address, "/stream.mjpg") as response:
        assert part(response) == second
        path.unlink()
        assert response.read() == b"--cupframe--\r\n"
    assert status(address)["state"] == "waiting"


def test_reject_nonregular_and_large_sources(viewer, server):
    address, path = viewer
    other = path.with_name("other.jpg")
    other.write_bytes(jpeg("red"))
    path.symlink_to(other)
    assert status(address)["state"] == "unavailable"
    path.unlink()
    os.mkfifo(path)
    assert status(address)["state"] == "invalid"
    path.unlink()
    with path.open("wb") as output:
        output.truncate(server.MAX_BYTES + 1)
    assert status(address)["state"] == "invalid"


def test_bad_paths_do_not_leak_descriptors(tmp_path, server):
    path = tmp_path / "current.jpg"
    label = path.with_suffix(".txt")
    path.mkdir()
    label.mkdir()
    with server.ViewerServer(path, port=0) as httpd:
        for _ in range(5):
            assert httpd.frame().state == "unavailable"
            assert httpd.controller() == ""
    # Linux closes both descriptors even when opening a directory fails.
    descriptors = Path("/proc/self/fd")
    assert not any(fd.resolve() in (path, label) for fd in descriptors.iterdir())


def test_explicit_recording_slots_are_separate_from_live(viewer):
    address, path = viewer
    saved = path.with_name("rec-scripted.mp4")
    label = saved.with_suffix(".txt")
    body = b"\x00\x00\x00\x18ftypisom" + bytes(120)
    saved.write_bytes(body)
    with get(address, "/recordings.json") as response:
        assert json.load(response) == {}
    label.write_text("State machine | seed 73\n")
    with get(address, "/recordings") as response:
        assert b"Recorded" in response.read()
    with get(address, "/recordings.json") as response:
        assert json.load(response) == {"scripted": "State machine | seed 73"}
    with get(address, "/recordings/scripted.mp4") as response:
        assert response.getheader("Content-Type") == "video/mp4"
        assert response.read() == body
    assert status(address)["state"] == "waiting"
    for key in ("../scripted", "private", "%2fscripted", "", "scripted.mp4"):
        with get(address, "/recordings/" + key + ".mp4") as response:
            assert response.status == 404
    link = path.with_name("rec-failure.mp4")
    link.with_suffix(".txt").write_text("Saved")
    link.symlink_to(saved)
    with get(address, "/recordings/failure.mp4") as response:
        assert response.status == 404
    saved.write_bytes(b"invalid video data")
    with get(address, "/recordings/scripted.mp4") as response:
        assert response.status == 404
    assert status(address)["state"] == "waiting"


def test_dashboard_counts_complete_rows_and_resets_for_new_runs(
    server, tmp_path, monkeypatch
):
    from cup_view import telemetry

    monkeypatch.setattr(
        telemetry, "cards", lambda: [{"id": 0, "utilization": 55, "gib": 7.4}]
    )
    tracker = server.Dashboard(tmp_path)
    assert tracker.sample("ACT | ../other") == {}
    run = tmp_path / "runs" / "demo"
    run.mkdir(parents=True)
    tr = tmp_path / "train" / "e1"
    tr.mkdir(parents=True)
    (tr / "run.json").write_text(
        '{"options":{"steps":20000},"status":"running","private":"excluded"}'
    )
    (tr / "metrics.csv").write_text(
        "steps,loss,epochs\n50,1.3,0.1\n100,0.6,0.2\n150,0."
    )
    file = run / "audit.jsonl"
    file.write_bytes(
        b'{"type":"result","status":"succeeded"}\n{"type":"result","status":"failed"'
    )
    snapshot = tracker.sample("State machine | demo")
    assert "private" not in json.dumps(snapshot)
    assert snapshot["training"]["step"] == 100
    assert snapshot["training"]["loss"] == 0.6
    assert snapshot["simulation"] == {
        "id": "demo",
        "successes": 1,
        "completed": 1,
        "unused": 0,
    }
    with file.open("ab") as f:
        f.write(b',"reason":"quota_complete"}\n')
    assert tracker.attempts("demo") == {
        "id": "demo",
        "successes": 1,
        "completed": 2,
        "unused": 1,
    }
    assert tracker.attempts("demo")["completed"] == 2
    file.write_bytes(b'{"type":"result","status":"failed"}\n')
    assert tracker.attempts("demo")["successes"] == 0
    assert tracker.sample("ACT | e1_dev")["simulation"] is None
    file.write_bytes(
        b'{"type":"result","status":"succeeded","strict_success":false}\n'
        b'{"type":"result","status":"succeeded","strict_success":true}\n'
    )
    probe = tracker.sample("State machine diagnostic | demo")
    assert probe["simulation"]["successes"] == 1
    assert probe["simulation"]["completed"] == 2
    assert probe["training"]["step"] == 100


def test_custom_camera_path_disables_dashboard(viewer):
    address, _ = viewer
    with get(address, "/metrics.json") as response:
        assert response.status == 200
        assert json.load(response) == {}
    with get(address, "/metrics.json", Host="other.example") as response:
        assert response.status == 403


def test_review_catalog_only_serves_verified_clips_in_current_split(viewer):
    address, frame = viewer
    with get(address, "/trials.json") as response:
        assert json.load(response) == {}
    index = frame.with_name("trials.json")
    video = frame.with_name("trial-dev-e1-0.mp4")
    body = b"0123ftypisom" + bytes(128)
    video.write_bytes(body)
    url = "/trials/e1/0.mp4?split=dev"
    with get(address, url) as response:
        assert response.status == 404
    public = {"split": "dev", "seed": 4107, "trials": []}
    index.write_text(
        json.dumps(
            {"data": public, "media": {"dev-e1-0": hashlib.sha256(body).hexdigest()}}
        )
    )
    with get(address, "/trials.json") as response:
        assert json.load(response) == public
    with get(address, url) as response:
        assert response.getheader("Content-Type") == "video/mp4"
        assert response.read() == body
    for path in (
        "/trials/e1/0.mp4?split=final",
        "/trials/e1/00.mp4?split=dev",
        "/trials/e2/0.mp4?split=dev",
        "/trials/e1/0.mp4",
        "/trials/../0.mp4?split=dev",
        "/trials/e1/0.mp4?split=dev&x=1",
        "/trials/e1/0.mp4?split=../",
    ):
        with get(address, path) as response:
            assert response.status == 404
    video.write_bytes(body + b"!")
    with get(address, url) as response:
        assert response.status == 404
    video.unlink()
    other = frame.with_name("other.mp4")
    other.write_bytes(body)
    video.symlink_to(other)
    with get(address, url) as response:
        assert response.status == 404
    index.write_text("[]")
    with get(address, "/trials.json") as response:
        assert json.load(response) == {}


def trial_catalog(frame, split, *, legacy=False):
    path = frame.with_name("trials.json" if legacy else f"trials-{split}.json")
    slot = f"{split}-e1-0"
    body = b"0123ftypisom" + split.encode()
    frame.with_name(f"trial-{slot}.mp4").write_bytes(body)
    public = {"split": split, "seed": 4107 if split == "dev" else 95173, "trials": []}
    catalog = {"data": public, "media": {slot: hashlib.sha256(body).hexdigest()}}
    publish(path, json.dumps(catalog).encode())
    return path, public, body


def read_catalog(address, split=None):
    url = "/trials.json" + (f"?split={split}" if split else "")
    with get(address, url) as response:
        assert response.status == 200
        assert response.getheader("Cache-Control") == "no-store"
        assert response.getheader("Content-Type") == "application/json"
        return json.load(response)


@pytest.mark.parametrize("legacy", [False, True])
def test_trial_catalog_transitions_without_restart(viewer, legacy):
    address, frame = viewer
    with get(address, "/trials") as response:
        assert response.status == 200
    for split in (None, "dev", "final"):
        assert read_catalog(address, split) == {}
    dev_path, dev, dev_clip = trial_catalog(frame, "dev", legacy=legacy)
    assert read_catalog(address) == read_catalog(address, "dev") == dev
    assert read_catalog(address, "final") == {}
    final_path, final, final_clip = trial_catalog(frame, "final")
    assert read_catalog(address) == read_catalog(address, "final") == final
    assert read_catalog(address, "dev") == dev
    url = "/trials/e1/0.mp4?split="
    for split, clip in (("dev", dev_clip), ("final", final_clip)):
        with get(address, url + split) as response:
            assert response.getheader("Content-Type") == "video/mp4"
            assert response.read() == clip
    # Identical policy and episode IDs must still use the requested split's hash.
    frame.with_name("trial-final-e1-0.mp4").write_bytes(dev_clip)
    with get(address, url + "final") as response:
        assert response.status == 404
    with get(address, url + "dev") as response:
        assert response.read() == dev_clip
    final_path.unlink()
    assert read_catalog(address) == dev
    assert read_catalog(address, "final") == {}
    trial_catalog(frame, "final")
    dev_path.unlink()
    assert read_catalog(address) == final
    assert read_catalog(address, "dev") == {}
    with get(address, url + "dev") as response:
        assert response.status == 404


def test_trial_catalog_rejects_mislabeled_or_unreadable_split(viewer, server):
    address, frame = viewer
    _, dev, _ = trial_catalog(frame, "dev")
    # A bad replacement must not silently fall back to stale metadata or clips.
    legacy, _, _ = trial_catalog(frame, "final", legacy=True)
    assert read_catalog(address)["split"] == "final"
    path = frame.with_name("trials-final.json")
    wrong = json.loads(legacy.read_bytes())
    wrong["data"] = dev
    for raw in (json.dumps(wrong), "[", "[]", "[" * 2000, " " * (server.MAX_INDEX + 1)):
        path.write_text(raw)
        assert read_catalog(address, "final") == {}
        assert read_catalog(address) == dev
        with get(address, "/trials/e1/0.mp4?split=final") as response:
            assert response.status == 404
    path.unlink()
    path.symlink_to(legacy)
    assert read_catalog(address, "final") == {}
    path.unlink()
    os.mkfifo(path)
    assert read_catalog(address, "final") == {}


def test_trial_catalog_routes_only_accept_explicit_local_selectors(viewer):
    address, frame = viewer
    trial_catalog(frame, "dev")
    for path in (
        "/trials-dev.json",
        "/trials-final.json",
        "/trials.json?split=other",
        "/trials.json?split=dev&split=final",
        "/trials.json?split=../",
        "/trials.json?split=dev&x=1",
    ):
        with get(address, path) as response:
            assert response.status == 404
    for path in ("/trials", "/trials.json?split=dev", "/trials/e1/0.mp4?split=dev"):
        with get(address, path, Host="example.org") as response:
            assert response.status == 403


def test_ended_run_is_distinct_from_a_temporary_pause(viewer):
    address, path = viewer
    publish(path, jpeg("red"), time.time() - 7)
    path.with_suffix(".txt").write_text("ACT | dev")
    path.with_suffix(".done").write_text("ACT | pilot")
    assert status(address)["state"] == "stale"
    path.with_suffix(".done").write_text("ACT | dev")
    assert status(address)["state"] == "idle"
    with get(address, "/current.jpg") as response:
        assert response.status == 503
    publish(path, jpeg("blue"))
    assert status(address)["state"] == "live"
