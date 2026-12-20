"""Validate the rendered course draft and create a local, flat ZIP archive."""

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path
from urllib.parse import urlparse

from pypdf import PdfReader

from build import HERE, SECTIONS, is_ready


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def check_pdf(path, facts, draft):
    r = PdfReader(path)
    require(1 <= len(r.pages) <= 15, "Invalid page count")
    outline = [t.title for t in r.outline]
    require(
        outline == [f"{i}. {h}" for i, h in enumerate(SECTIONS, 1)],
        "Missing section or wrong outline order",
    )
    full, urls = [], []
    for i, page in enumerate(r.pages, 1):
        text = page.extract_text()
        require(len(text) > 180, f"Sparse PDF page {i}")
        require("�" not in text and "\x00" not in text, f"Unreadable glyph on page {i}")
        full.append(text)
        for a in page.get("/Annots", []):
            action = a.get_object().get("/A", {})
            if "/URI" in action:
                url = str(action["/URI"])
                u = urlparse(url)
                require(
                    u.scheme == "https"
                    and u.hostname
                    and not u.username
                    and not u.password,
                    "Bad URL",
                )
                urls.append(url)
    body = " ".join(" ".join(full).split())
    headings = [body.index(h) for h in SECTIONS]
    require(headings == sorted(headings), "Wrong section order")
    require(("TODO" in body) == draft, "Wrong draft marking")
    require(len(urls) >= 4, "References missing")
    for v in facts["models"].values():
        require(
            v["weights"][:14] in body and v["dataset_sha256"][:14] in body,
            "Missing data or weight identity",
        )
    for run in facts["trials"].values():
        for split in ("dev", "final"):
            if split in run:
                g = run[split]["groups"]["overall"]
                require(
                    f"{g['successes']}/{g['trials']}" in body, f"Missing {split} score"
                )
    require(
        "/home/" not in body and "Bearer " not in body,
        "Unexpected local or private value",
    )
    return {"pages": len(r.pages), "outline": outline, "links": urls, "draft": draft}


def package(report, facts, credits, folder):
    draft = not is_ready(credits, facts)
    name = credits["group_id"] or "TODO"
    require(
        re.fullmatch(r"[A-Za-z0-9_-]+", name), "Use only the institution's group ID"
    )
    details = check_pdf(report, facts, draft)
    body = report.read_bytes()
    details["pdf_sha256"] = hashlib.sha256(body).hexdigest()
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (name + "_cp.zip")
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        entry = zipfile.ZipInfo("report.pdf", (2026, 12, 20, 0, 0, 0))
        entry.compress_type = zipfile.ZIP_DEFLATED
        entry.external_attr = 0o100644 << 16
        z.writestr(entry, body)
    with zipfile.ZipFile(tmp) as z:
        require(
            z.namelist() == ["report.pdf"] and z.testzip() is None,
            "Invalid ZIP root or CRC",
        )
        require(z.read("report.pdf") == body, "PDF changed during packaging")
    tmp.replace(path)
    details["zip_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    details["zip"] = path.name
    (folder / "checks.json").write_text(json.dumps(details, indent=2) + "\n")
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts", type=Path, default=HERE / "facts.json")
    parser.add_argument("--credits", type=Path, default=HERE / "credits.json")
    parser.add_argument("--report", type=Path, default=HERE.parent / "report.pdf")
    parser.add_argument(
        "--folder", type=Path, default=HERE.parent / "outputs/submission"
    )
    args = parser.parse_args()
    package(
        args.report,
        json.loads(args.facts.read_text()),
        json.loads(args.credits.read_text()),
        args.folder,
    )
