"""Stage the checked English PDF, flat archive and PNG pages for Windows loopback viewing."""

import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from report.tables import export

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, sha):
    if (
        path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size <= 64 * 2**20
    ):
        raise ValueError(f"Invalid report source {path.name}")
    data = path.read_bytes()
    if digest(data) != sha:
        raise ValueError("Artifact changed after packaging")
    return data


def stage_tables(root, scratch):
    """Only serve aggregates reproduced from the same measurements as the PDF."""
    facts = root / "report/facts.json"
    if not facts.is_file():
        return {}
    tables = scratch / "tables"
    export(json.loads(facts.read_text()), tables)
    hashes = {}
    for path in sorted(tables.glob("*.csv")):
        data = path.read_bytes()
        source = root / "report/tables" / path.name
        if not source.is_file() or source.read_bytes().replace(b"\r\n", b"\n") != data:
            raise ValueError(f"Regenerate {path.name} from the measured report facts")
        hashes[path.stem] = digest(data)
        path.replace(scratch / ("report-" + path.name))
    return hashes


def stage(root=ROOT):
    folder = root / "outputs/submission"
    info = json.loads((folder / "checks.json").read_text())
    manifest = {
        k: info[k] for k in ("draft", "pages", "pdf_sha256", "zip_sha256", "zip")
    }
    if (
        type(info["draft"]) is not bool
        or type(info["pages"]) is not int
        or not 1 <= info["pages"] <= 15
    ):
        raise ValueError("Invalid status or page count")
    if not re.fullmatch(r"[A-Za-z0-9_-]+_cp\.zip", info["zip"]):
        raise ValueError("Unexpected archive name")
    pdf = checked(root / "report.pdf", info["pdf_sha256"])
    archive = checked(folder / info["zip"], info["zip_sha256"])
    live = root / "outputs/live"
    live.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=live) as tmp:
        scratch = Path(tmp)
        manifest["table_sha256"] = stage_tables(root, scratch)
        (scratch / "report.pdf").write_bytes(pdf)
        (scratch / "report.zip").write_bytes(archive)
        with zipfile.ZipFile(scratch / "report.zip") as zf:
            if (
                zf.namelist() != ["report.pdf"]
                or zf.getinfo("report.pdf").file_size != len(pdf)
                or zf.read("report.pdf") != pdf
            ):
                raise ValueError("The archive must contain just the checked PDF")
        subprocess.run(
            ["pdftoppm", "-png", "-scale-to", "1800", "report.pdf", "page"],
            cwd=scratch,
            check=True,
        )
        renders = sorted(
            scratch.glob("page-*.png"), key=lambda p: int(p.stem.split("-")[1])
        )
        if len(renders) != info["pages"]:
            raise ValueError("Rendered page count differs from the PDF check")
        manifest["page_sha256"] = []
        for i, path in enumerate(renders, start=1):
            if not 0 < path.stat().st_size <= 8 * 2**20:
                raise ValueError(f"Check preview size on page {i}")
            data = path.read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Bad preview image")
            manifest["page_sha256"].append(digest(data))
            path.replace(scratch / f"report-{i:02d}.png")
        # The viewer serves a payload only after its hash matches the current manifest.
        for path in scratch.glob("report*"):
            path.replace(live / path.name)
        index = scratch / "report.json"
        index.write_text(json.dumps(manifest, indent=2) + "\n")
        index.replace(live / "report.json")
    return manifest


if __name__ == "__main__":
    data = stage()
    kind = "draft" if data["draft"] else "report"
    print(
        f"Staged {data['pages']}-page {kind} and {data['zip']} for http://127.0.0.1:8765/report"
    )
