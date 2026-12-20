import csv
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from scripts.cup_pipeline.check_collection import summarize
from scripts.store import _write_json


def test_export_light_cells(tmp_path):
    path = tmp_path / "check.json"
    _write_json(
        SimpleNamespace(json=path),
        SimpleNamespace(
            to_dict=lambda: {"cells": {(0, 1): {"intensity": Decimal("2500.5")}}}
        ),
    )
    assert json.loads(path.read_text()) == {"cells": {"[0, 1]": {"intensity": 2500.5}}}


def test_quota_and_failed_slot(tmp_path):
    (tmp_path / "meta/episodes").mkdir(parents=True)
    (tmp_path / "meta/info.json").write_text('{"total_episodes":1}')
    rows = [
        dict(
            type="result",
            episode=i,
            env_id=i,
            status=status,
            reason=reason,
            first_strict_step=None,
            strict_success=strict,
        )
        for i, (status, reason, strict) in enumerate(
            [
                ("failed", "final_geometry", False),
                ("succeeded", "state_machine_done", True),
                ("failed", "quota_complete", True),
            ]
        )
    ]
    (tmp_path / "audit.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    )
    with pytest.raises(ValueError):
        summarize(tmp_path, tmp_path, 2)
    assert summarize(tmp_path, tmp_path, 1) == {
        "accepted": 1,
        "quota_complete": 1,
        "final_geometry": 1,
    }
    with (tmp_path / "attempts.csv").open() as fp:
        assert [r["episode"] for r in csv.DictReader(fp)] == ["", "0", ""]
