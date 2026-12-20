"""Read a single atomically replaced JPEG and serve it on IPv4 loopback."""

import argparse
import hashlib
import json
import os
import re
import stat
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if __package__:
    from .telemetry import Dashboard
else:
    from telemetry import Dashboard

HOST = "127.0.0.1"
PORT = 8765
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "outputs/live/current.jpg"
MAX_BYTES = 8 * 1024 * 1024
PAGE = Path(__file__).with_name("index.html").read_bytes()
RECORDINGS = Path(__file__).with_name("recordings.html").read_bytes()
SLOTS = ("scripted", "smoke", "development", "baseline", "selected", "failure")
MAX_VIDEO = 24 * 1024 * 1024
MAX_INDEX = 2 * 1024 * 1024
TRIAL_URL = re.compile(r"/trials/(e[1-9])/(0|[1-9][0-9]?)\.mp4\?split=(dev|final)")


def live_path() -> Path:
    return Path(os.environ.get("CUP_LIVE_PATH") or DEFAULT_PATH).expanduser().absolute()


def open_local_file(path: str, flags: int) -> int:
    # Avoid blocking on a FIFO or following a replaced file into another path.
    return os.open(path, flags | os.O_NONBLOCK | os.O_NOFOLLOW)


def read_limited(path: Path, limit: int):
    try:
        with open(path, "rb", opener=open_local_file) as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
                return None
            body = source.read(info.st_size + 1)
            return body if len(body) == info.st_size else None
    except (OSError, ValueError):
        return None


@dataclass(frozen=True)
class Frame:
    state: str
    age_s: float | None = None
    jpeg: bytes = b""
    stamp: tuple[int, ...] = ()


class ViewerServer(ThreadingHTTPServer):
    def __init__(self, path: Path, *, port=PORT, fps=15, stale_after=5):
        self.path = path
        self.dashboard = Dashboard(path.parent.parent) if path == DEFAULT_PATH else None
        self.interval = 1 / fps
        self.stale_after = stale_after
        super().__init__((HOST, port), ViewerHandler)

    def controller(self) -> str:
        # The optional sidecar is a short, plain-text label from the producer.
        return self.label(self.path.with_suffix(".txt"))

    @staticmethod
    def label(path):
        try:
            with open(path, "rb", opener=open_local_file) as source:
                if stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                    line = source.readline(512)
                    return line.decode("utf-8", errors="replace").strip()
        except (OSError, ValueError):
            pass
        return ""

    def recording(self, slot, *, read=False):
        if slot not in SLOTS:
            return None
        path = self.path.with_name("rec-" + slot + ".mp4")
        label = self.label(path.with_suffix(".txt"))
        if not label:
            return None
        try:
            with open(path, "rb", opener=open_local_file) as source:
                info = os.fstat(source.fileno())
                if (
                    not stat.S_ISREG(info.st_mode)
                    or not 12 <= info.st_size <= MAX_VIDEO
                ):
                    return None
                if source.read(12)[4:8] != b"ftyp":
                    return None
                if not read:
                    return label
                source.seek(0)
                data = source.read(info.st_size + 1)
                return data if len(data) == info.st_size else None
        except (OSError, ValueError):
            return None

    def trial_index(self):
        data = read_limited(self.path.with_name("trials.json"), MAX_INDEX)
        try:
            obj = json.loads(data or b"{}")
            if isinstance(obj.get("data"), dict) and isinstance(obj.get("media"), dict):
                return obj["data"], obj["media"]
        except (ValueError, AttributeError):
            pass
        return {}, {}

    def trial(self, match):
        key, index, split = match.groups()
        public, media = self.trial_index()
        slot = f"{split}-{key}-{index}"
        if public.get("split") != split or slot not in media:
            return None
        body = read_limited(self.path.with_name(f"trial-{slot}.mp4"), MAX_VIDEO)
        if (
            body
            and body[4:8] == b"ftyp"
            and hashlib.sha256(body).hexdigest() == media[slot]
        ):
            return body
        return None

    def frame(self, previous: Frame | None = None) -> Frame:
        # An atomic replacement may happen between any two calls. Check the
        # metadata and read the bytes from the very same open file descriptor.
        try:
            with open(self.path, "rb", opener=open_local_file) as source:
                info = os.fstat(source.fileno())
                age = time.time() - info.st_mtime
                if age < -1:
                    # A future mtime could make an abandoned frame look live.
                    return Frame("invalid")
                age = max(0.0, age)
                if not stat.S_ISREG(info.st_mode) or not 4 <= info.st_size <= MAX_BYTES:
                    return Frame("invalid", age)
                if age >= self.stale_after:
                    ended = self.label(self.path.with_suffix(".done"))
                    if ended and ended == self.controller():
                        return Frame("idle", age)
                    return Frame("stale", age)
                stamp = (info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size)
                if previous and previous.stamp == stamp:
                    return previous
                data = source.read(info.st_size + 1)
        except FileNotFoundError:
            return Frame("waiting")
        except OSError:
            return Frame("unavailable")
        # Reject incomplete writes without decoding or re-encoding camera data.
        if (
            len(data) != info.st_size
            or not data.startswith(b"\xff\xd8")
            or not data.endswith(b"\xff\xd9")
        ):
            return Frame("invalid", age)
        return Frame("live", age, data, stamp)


class ViewerHandler(BaseHTTPRequestHandler):
    server: ViewerServer
    timeout = 5

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            # A closed browser, lost tunnel or slow reader only ends this request.
            pass

    def log_request(self, code="-", size="-"):
        # Avoid logging a health check every second in long-running tmux sessions.
        if getattr(self, "path", "") != "/status.json":
            super().log_request(code, size)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        super().end_headers()

    def reply(self, code: int, content_type: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if code == 503:
            self.send_header("Retry-After", "1")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        # Accept an alternate local port on the Windows side of the tunnel.
        if self.headers.get("Host", "").partition(":")[0].lower() not in (
            HOST,
            "localhost",
        ):
            self.send_error(403)
            return
        route = self.path.partition("?")[0]
        if route == "/":
            self.reply(200, "text/html; charset=utf-8", PAGE)
            return
        if route == "/recordings":
            self.reply(200, "text/html; charset=utf-8", RECORDINGS)
            return
        if route == "/trials":
            self.reply(
                200,
                "text/html; charset=utf-8",
                Path(__file__).with_name("trials.html").read_bytes(),
            )
            return
        if route == "/trials.json":
            public, _ = self.server.trial_index()
            self.reply(
                200, "application/json", json.dumps(public, allow_nan=False).encode()
            )
            return
        if match := TRIAL_URL.fullmatch(self.path):
            video = self.server.trial(match)
            if video is None:
                self.send_error(404)
            else:
                self.reply(200, "video/mp4", video)
            return
        if route == "/metrics.json":
            tracker = self.server.dashboard
            data = tracker.sample(self.server.controller()) if tracker else {}
            self.reply(
                200, "application/json", json.dumps(data, allow_nan=False).encode()
            )
            return
        if route == "/recordings.json":
            slots = {
                slot: label
                for slot in SLOTS
                if (label := self.server.recording(slot)) is not None
            }
            self.reply(200, "application/json", json.dumps(slots).encode())
            return
        if route.startswith("/recordings/") and route.endswith(".mp4"):
            data = self.server.recording(route[len("/recordings/") : -4], read=True)
            if data is None:
                self.send_error(404)
            else:
                self.reply(200, "video/mp4", data)
            return
        if route not in ("/status.json", "/current.jpg", "/stream.mjpg"):
            self.send_error(404)
            return

        frame = self.server.frame()
        if route == "/status.json":
            status = {
                "service": "cup-view",
                "controller": self.server.controller(),
                "state": frame.state,
                "age_s": frame.age_s,
                "stale_after_s": self.server.stale_after,
            }
            self.reply(200, "application/json", json.dumps(status).encode())
        elif frame.state != "live":
            self.reply(503, "text/plain", frame.state.encode())
        elif route == "/current.jpg":
            self.reply(200, "image/jpeg", frame.jpeg)
        else:
            self.stream(frame)

    def stream(self, frame: Frame):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=cupframe")
        self.end_headers()
        previous = None
        while frame.state == "live":
            if frame is not previous:
                self.wfile.write(b"--cupframe\r\nContent-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(frame.jpeg)}\r\n\r\n".encode())
                self.wfile.write(frame.jpeg)
                self.wfile.write(b"\r\n")
                previous = frame
            time.sleep(self.server.interval)
            frame = self.server.frame(previous)
        self.wfile.write(b"--cupframe--\r\n")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=f"Listens only on {HOST}:{PORT}. Set CUP_LIVE_PATH to override {DEFAULT_PATH}.",
    )
    parser.add_argument(
        "--fps", type=int, default=15, help="Maximum send rate (1-60, default 15)"
    )
    parser.add_argument(
        "--stale-after",
        type=float,
        default=5,
        help="Frame expiry in seconds (default 5)",
    )
    args = parser.parse_args()
    if not 1 <= args.fps <= 60 or not 0 < args.stale_after < float("inf"):
        parser.error("Use 1-60 fps and a finite, positive stale interval.")
    try:
        server = ViewerServer(live_path(), fps=args.fps, stale_after=args.stale_after)
    except OSError as exc:
        parser.exit(1, f"Cannot listen on {HOST}:{PORT} ({exc}).\n")
    with server:
        print(f"Serving {server.path} at http://{HOST}:{PORT}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
