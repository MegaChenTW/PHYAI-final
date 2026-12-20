"""Exercise the 15-page boundary with anonymous layout fixtures and no publication."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"


@pytest.fixture
def render(monkeypatch):
    deps = ROOT / "outputs/report_deps"
    monkeypatch.syspath_prepend(str(deps))
    pytest.importorskip("reportlab")
    pytest.importorskip("pypdf")
    if not Path(
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
    ).is_file():
        pytest.skip("The lab's Liberation fonts are required for the report")
    with TemporaryDirectory() as folder:
        scratch = Path(folder)
        metadata = scratch / "credits.json"
        pdf = scratch / "proof.pdf"

        def execute(script, *args):
            return subprocess.run(
                [sys.executable, REPORT / script, "--credits", metadata, *args],
                cwd=scratch,
                env={**os.environ, "PYTHONPATH": str(deps)},
                text=True,
                capture_output=True,
            )

        def check(credits, error=None):
            metadata.write_text(json.dumps(credits))
            result = execute("build.py", "--out", pdf)
            if error:
                assert result.returncode and error in result.stderr
                return
            assert result.returncode == 0, result.stderr
            result = execute("package.py", "--report", pdf, "--folder", scratch)
            assert result.returncode == 0, result.stderr
            return json.loads((scratch / "checks.json").read_text())

        yield check


def layout_fields():
    # Only synthetic row widths are relevant. All files stay in a temporary directory.
    credits = json.loads((REPORT / "credits.json").read_text())
    credits.update(
        repository="https://example.invalid/repo",
        group_id="LAYOUT_TEST",
        members=[
            {
                "name": f"[Layout row {i}]",
                "work": "This placeholder exercises line wrapping in the responsibilities column without naming any participant.",
                "share": share,
            }
            for i, share in enumerate((17, 17, 17, 17, 16, 16))
        ],
        published_commit=None,
        datasets={},
        checkpoint=None,
        verified_public_access=False,
    )
    return credits


def test_partial_metadata_keeps_draft(render):
    report = render(layout_fields())
    assert report["pages"] == 15 and report["draft"]
    assert len(report["links"]) == 4


def test_six_wrapped_rows_and_every_link_fit_on_page_15(render):
    credits = layout_fields()
    models = json.loads((REPORT / "facts.json").read_text())["models"]
    credits["datasets"] = {
        key: {"revision": "f" * 40, "url": f"https://example.invalid/data/{key}"}
        for key in models
    }
    credits.update(
        checkpoint={"revision": "a" * 40, "url": "https://example.invalid/model"},
        published_commit="b" * 40,
        verified_public_access=True,
    )
    report = render(credits)
    assert report["pages"] == 15 and not report["draft"]
    links = set(report["links"])
    assert len(links) == len(models) + 6
    assert {item["url"] for item in credits["datasets"].values()} <= links
    assert credits["checkpoint"]["url"] in links
    assert credits["repository"] + "/tree/" + credits["published_commit"] in links


def test_invalid_contribution_total_stops_the_build(render):
    credits = layout_fields()
    credits["members"].pop()
    render(credits, error="Check the student contributions and total")
