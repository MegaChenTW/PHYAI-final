"""CPU checks of the two additional training distributions."""

import csv
import math

import pytest

from packages.simulator.src.simulator.utils.cup_sampling import CELLS, ORIGINS, CupSampler, cell


def feedback(path):
    with path.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            "object i j x_min x_max y_min y_max in_area episodes minimum successes trials".split()
        )
        for name, (x, y) in ORIGINS.items():
            for i, j in CELLS:
                writer.writerow(
                    [
                        name,
                        i,
                        j,
                        x + 0.05 * i,
                        x + 0.05 * (i + 1),
                        y + 0.05 * j,
                        y + 0.05 * (j + 1),
                        True,
                        0,
                        2,
                        0,
                        1 + (i == 2),
                    ]
                )
    return path


@pytest.mark.parametrize("targeted", [True, False])
def test_sampling(tmp_path, targeted):
    source = feedback(tmp_path / "feedback.csv") if targeted else None
    s = CupSampler(670, source)
    replica = CupSampler(670, source)
    for _ in range(13):
        positions = s.batch(4)
        assert positions == replica.batch(4)
        for pos in positions:
            assert math.dist(*pos.values()) >= 0.11
            assert all(cell(k, v) in CELLS for k, v in pos.items())
            s.accept(pos)
            replica.accept(pos)
    if targeted:
        assert min(s.counts.values()) >= 2
    assert sum(s.counts.values()) == 104


def test_bad_feedback(tmp_path):
    path = feedback(tmp_path / "feedback.csv")
    path.write_text(path.read_text().replace("8.8,", "8.9,"))
    with pytest.raises(ValueError):
        CupSampler(100, path)


def test_edges():
    assert cell("pink_cup", (9.2, 6.58)) == (3, 3)
    assert cell("blue_cup", (8.85, 6.38)) == (1, 0)
    assert cell("blue_cup", (9.001, 6.48)) is None
