"""Staging tests use a single local report figure in a scratch directory."""

import json
from pathlib import Path
import shutil
import zipfile

import pytest

from report.preview import digest, stage


def fixture(root):
    folder = root / "outputs/submission"
    folder.mkdir(parents=True)
    pdf = (Path(__file__).resolve().parents[1] / "report/figures/task.pdf").read_bytes()
    (root / "report.pdf").write_bytes(pdf)
    archive = folder / "TODO_cp.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("report.pdf", pdf)
    checks = {
        "draft": True,
        "pages": 1,
        "zip": archive.name,
        "pdf_sha256": digest(pdf),
        "zip_sha256": digest(archive.read_bytes()),
    }
    path = folder / "checks.json"
    path.write_text(json.dumps(checks))
    return path, checks


@pytest.mark.skipif(
    not shutil.which("pdftoppm"), reason="Poppler is needed to render a preview"
)
def test_rendered_preview_matches_package(tmp_path):
    _, checks = fixture(tmp_path)
    index = stage(tmp_path)
    folder = tmp_path / "outputs/live"
    assert index == json.loads((folder / "report.json").read_text())
    assert index["page_sha256"] == [digest((folder / "report-01.png").read_bytes())]
    assert all(index[k] == v for k, v in checks.items())
    assert digest((folder / "report.zip").read_bytes()) == checks["zip_sha256"]
    (tmp_path / "report.pdf").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        stage(tmp_path)
    assert index == json.loads((folder / "report.json").read_text())


@pytest.mark.parametrize(
    "field,value", [("zip", "../TODO_cp.zip"), ("pages", 16), ("draft", 1)]
)
def test_invalid_package_fields_not_staged(tmp_path, field, value):
    path, meta = fixture(tmp_path)
    path.write_text(json.dumps({**meta, field: value}))
    with pytest.raises(ValueError):
        stage(tmp_path)
    assert not (tmp_path / "outputs/live/report.json").exists()


@pytest.mark.skipif(not shutil.which("pdftoppm"), reason="Poppler is needed")
def test_only_reproduced_tables_accompany_the_report(tmp_path):
    from report.tables import export

    fixture(tmp_path)
    facts = {
        "models": {
            "e1": dict(
                episodes=2,
                frames=1190,
                covered={"blue_cup": 0, "pink_cup": 0},
                pose_violations=32,
                pose_warnings=0,
                light_violations=9,
                light_warnings=0,
                tail_mean=0.1,
                dataset_sha256="a" * 64,
                weights="b" * 64,
                git="c" * 40,
            )
        },
        "trials": {},
    }
    tables = tmp_path / "report/tables"
    export(facts, tables)
    (tables.parent / "facts.json").write_text(json.dumps(facts))
    (tables / "other.csv").write_text("private")
    index = stage(tmp_path)
    live = tmp_path / "outputs/live"
    data = (tables / "datasets.csv").read_bytes()
    assert index["table_sha256"] == {"datasets": digest(data)}
    assert (live / "report-datasets.csv").read_bytes() == data
    assert not (live / "report-other.csv").exists()
    (tables / "datasets.csv").write_bytes(b"edited")
    with pytest.raises(ValueError, match="datasets.csv"):
        stage(tmp_path)
    assert index == json.loads((live / "report.json").read_text())
    assert (live / "report-datasets.csv").read_bytes() == data
