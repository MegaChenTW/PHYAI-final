"""Check the read-only report routes with synthetic files on IPv4 loopback."""

import hashlib
import json
import os
from contextlib import closing
from http.client import HTTPConnection, parse_headers
from io import BytesIO
from pathlib import Path
from threading import Thread
from zipfile import ZipFile

import pytest
from PIL import Image


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from cup_view import server

    with server.ViewerServer(tmp_path / "current.jpg", port=0) as httpd:
        assert httpd.server_address[0] == "127.0.0.1"
        thread = Thread(target=httpd.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield httpd
        finally:
            httpd.shutdown()
            thread.join(timeout=2)


def get(viewer, route, **headers):
    with closing(HTTPConnection(*viewer.server_address, timeout=3)) as conn:
        conn.request("GET", route, headers=headers)
        with conn.getresponse() as response:
            return response.status, response.headers, response.read()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def report(tmp_path):
    pdf = tmp_path / "report.pdf"
    archive = tmp_path / "report.zip"
    pages = [tmp_path / f"report-{n:02d}.png" for n in (1, 2)]
    images = [Image.new("RGB", (12, 18), color) for color in ("blue", "pink")]
    images[0].save(tmp_path / "current.jpg")
    images[0].save(pdf, save_all=True, append_images=images[1:])
    with ZipFile(archive, "w") as z:
        z.write(pdf, "report.pdf")
    for image, path in zip(images, pages):
        image.save(path)
    data = {
        "draft": True,
        "pages": 2,
        "pdf_sha256": digest(pdf),
        "zip_sha256": digest(archive),
        "zip": "TODO_cp.zip",
        "page_sha256": [digest(path) for path in pages],
        "private": "do-not-serve",
    }
    (tmp_path / "report.json").write_text(json.dumps(data))
    return data


def test_pending_then_published_without_restart(viewer, tmp_path, report):
    manifest = tmp_path / "report.json"
    manifest.unlink()
    camera = get(viewer, "/")[2]
    assert b'href="/report" target="_blank"' in camera and b"/stream.mjpg" in camera
    code, _, page = get(viewer, "/report")
    assert code == 200 and b"Report pending" in page
    assert b"<img" not in page and b"Draft" not in page
    for route in ("/report.pdf", "/report.zip", "/report-01.png"):
        assert get(viewer, route)[0] == 404
    manifest.write_text(json.dumps(report))
    code, headers, page = get(viewer, "/report")
    assert code == 200 and headers["Content-Type"].startswith("text/html")
    assert b"Draft" in page and b"do-not-serve" not in page
    assert b'href="/"' in page and b'href="/trials"' in page
    assert b'href="/report.pdf"' in page and b'href="/report.zip"' in page
    assert b"/report-01.png" in page and b"/report-02.png" in page
    assert b"/report-03.png" not in page and b'loading="lazy"' in page
    assert b"<script" not in page and b"<iframe" not in page
    report.update(draft=False, zip="Group_2-A_cp.zip")
    manifest.write_text(json.dumps(report))
    assert b"Draft" not in get(viewer, "/report")[2]
    assert get(viewer, "/report.zip")[1]["Content-Disposition"] == (
        'attachment; filename="Group_2-A_cp.zip"'
    )
    assert get(viewer, "/current.jpg")[2] == (tmp_path / "current.jpg").read_bytes()


def test_report_download_during_live_stream(viewer, tmp_path, report):
    def frame():
        assert stream.readline() == b"--cupframe\r\n"
        size = int(parse_headers(stream)["Content-Length"])
        return stream.read(size + 2)

    current = tmp_path / "current.jpg"
    with closing(HTTPConnection(*viewer.server_address, timeout=3)) as conn:
        conn.request("GET", "/stream.mjpg")
        with conn.getresponse() as stream:
            assert frame() == current.read_bytes() + b"\r\n"
            assert get(viewer, "/report")[0] == 200
            assert get(viewer, "/report.zip")[0] == 200
            replacement = tmp_path / "next.jpg"
            Image.new("RGB", (12, 18), "red").save(replacement)
            replacement.replace(current)
            assert frame() == current.read_bytes() + b"\r\n"


@pytest.mark.parametrize(
    "name, mime, filename",
    [
        ("report.pdf", "application/pdf", "report.pdf"),
        ("report.zip", "application/zip", "TODO_cp.zip"),
        ("report-01.png", "image/png", None),
        ("report-02.png", "image/png", None),
    ],
)
def test_verified_bytes_only(viewer, tmp_path, report, name, mime, filename):
    path = tmp_path / name
    code, headers, body = get(viewer, "/" + name)
    assert code == 200 and body == path.read_bytes()
    assert headers["Content-Type"] == mime
    assert int(headers["Content-Length"]) == len(body)
    assert headers["Cache-Control"] == "no-store"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Content-Disposition"] == (
        f'attachment; filename="{filename}"' if filename else None
    )
    if filename == "TODO_cp.zip":
        with ZipFile(BytesIO(body)) as archive:
            assert archive.namelist() == ["report.pdf"]
    path.write_bytes(body[:20] + bytes([body[20] ^ 1]) + body[21:])
    assert get(viewer, "/" + name)[0] == 404
    for invalid in (b"<html>Wrong type</html>", body[:24]):
        # Even an exact digest must not authorize another type or a truncated file.
        path.write_bytes(invalid)
        if name.endswith(".png"):
            report["page_sha256"][int(path.stem[-2:]) - 1] = digest(path)
        else:
            report[path.suffix[1:] + "_sha256"] = digest(path)
        (tmp_path / "report.json").write_text(json.dumps(report))
        assert get(viewer, "/" + name)[0] == 404


def test_only_named_pages_and_local_hosts(viewer, tmp_path, report):
    page = tmp_path / "report-15.png"
    page.write_bytes((tmp_path / "report-01.png").read_bytes())
    for route in (
        "/report.json",
        "/report.html",
        "/report-00.png",
        "/report-1.png",
        "/report-15.png",
        "/report-16.png",
        "/report-01.png/../report.pdf",
        "/report%2f..%2freport.pdf",
        "/report.zip?name=other",
        "/TODO_cp.zip",
    ):
        assert get(viewer, route)[0] == 404
    for route in ("/report", "/report.pdf", "/report.zip", "/report-01.png"):
        assert get(viewer, route, Host="example.org")[0] == 403
    report.update(pages=15, page_sha256=[digest(page)] * 15)
    (tmp_path / "report.json").write_text(json.dumps(report))
    assert b"/report-15.png" in get(viewer, "/report")[2]
    assert get(viewer, "/report-15.png", Host="localhost:9999")[2] == page.read_bytes()


def test_invalid_manifest_fails_closed(viewer, tmp_path, report):
    manifest = tmp_path / "report.json"
    for raw in ("{", "[]", "null", "[" * 2000, " " * 65536 + json.dumps(report)):
        manifest.write_text(raw)
        assert b"Report pending" in get(viewer, "/report")[2]
        assert get(viewer, "/report.pdf")[0] == 404
    for key, invalid in (
        ("draft", 1),
        ("pages", True),
        ("pages", 2.0),
        ("pages", 0),
        ("pages", 16),
        ("page_sha256", []),
        ("page_sha256", ["a" * 64, "X" * 64]),
        ("pdf_sha256", "a" * 63),
        ("zip_sha256", None),
        ("zip", "../report_cp.zip"),
        ("zip", "a\r\nX-Bad: 1_cp.zip"),
    ):
        manifest.write_text(json.dumps({**report, key: invalid}))
        assert get(viewer, "/report.zip")[0] == 404
        assert get(viewer, "/report-01.png")[0] == 404


@pytest.mark.parametrize(
    "name", ["report.json", "report.pdf", "report.zip", "report-01.png"]
)
def test_no_symlink_or_fifo(viewer, tmp_path, report, name):
    path = tmp_path / name
    route = "/report.pdf" if name == "report.json" else "/" + name
    other = path.rename(tmp_path / "other")
    path.symlink_to(other)
    assert get(viewer, route)[0] == 404
    path.unlink()
    os.mkfifo(path)
    assert get(viewer, route)[0] == 404


def test_no_symlinked_live_directory(viewer, tmp_path, report):
    folder = tmp_path / "files"
    folder.mkdir()
    for path in tmp_path.glob("report*"):
        path.rename(folder / path.name)
    link = tmp_path / "live"
    link.symlink_to(folder, target_is_directory=True)
    viewer.path = link / "current.jpg"
    assert b"Report pending" in get(viewer, "/report")[2]
    assert get(viewer, "/report.pdf")[0] == 404


def test_checked_aggregate_downloads_are_separate_from_the_zip(
    viewer, tmp_path, report
):
    file = tmp_path / "report-groups.csv"
    file.write_text("split,policy,successes,trials\ndev,e1,1,2\n", encoding="utf-8-sig")
    manifest = tmp_path / "report.json"
    route = "/" + file.name
    assert get(viewer, route)[0] == 404
    report["table_sha256"] = {"groups": digest(file)}
    manifest.write_text(json.dumps(report))
    code, headers, data = get(viewer, route)
    assert code == 200 and data == file.read_bytes()
    assert headers["Content-Disposition"] == 'attachment; filename="groups.csv"'
    assert headers["Content-Type"] == "text/csv; charset=utf-8"
    page = get(viewer, "/report")[2]
    assert route.encode() in page and b"/report-pairs.csv" not in page
    assert get(viewer, route, Host="example.org")[0] == 403
    assert get(viewer, route + "?name=other")[0] == 404
    with ZipFile(BytesIO(get(viewer, "/report.zip")[2])) as archive:
        assert archive.namelist() == ["report.pdf"]
    file.write_bytes(data + b"extra")
    assert get(viewer, route)[0] == 404
    report["table_sha256"] = {"other": digest(file)}
    file.rename(tmp_path / "report-other.csv")
    manifest.write_text(json.dumps(report))
    assert get(viewer, "/report-other.csv")[0] == 404


@pytest.mark.parametrize("name", ["report.pdf", "report.zip", "report-01.png"])
def test_limit_inclusive_for_verified_files(
    viewer, tmp_path, report, monkeypatch, name
):
    from cup_view import server

    is_page = name.endswith(".png")
    setting = "MAX_BYTES" if is_page else "MAX_REPORT"
    assert getattr(server, setting) == (8 if is_page else 64) * 1024 * 1024
    # Exercise both boundaries without allocating a full-size report.
    size = (tmp_path / name).stat().st_size
    monkeypatch.setattr(server, setting, size)
    assert get(viewer, "/" + name)[0] == 200
    monkeypatch.setattr(server, setting, size - 1)
    assert get(viewer, "/" + name)[0] == 404
