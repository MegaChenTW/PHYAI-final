"""The physics recorder stores lighting at every frame, even when videos update more slowly."""

import numpy as np
import pytest

from report.acquisition import verify_lights


def test_rejected_proposal_still_consumes_a_light_draw():
    attempts = [
        {
            "attempt": str(i + 1),
            "outcome": "accepted" if i != 3 else "final_geometry",
            "episode": str(i if i < 3 else i - 1),
        }
        for i in range(5)
    ]
    recorded = np.repeat(
        np.array(
            [
                [4766.5396, 5808.2686],
                [4948.819, 5469.8667],
                [5136.1562, 5773.562],
                [4540.312, 5350.365],
            ],
            dtype=np.float32,
        ),
        595,
        axis=0,
    )
    result = verify_lights(1101, attempts, recorded)
    assert result["records_verified"] == 2380
    with pytest.raises(ValueError, match="seed"):
        verify_lights(1101, attempts, recorded, wide=True)
    recorded[1, 0] = 5000
    with pytest.raises(ValueError, match="seed"):
        verify_lights(1101, attempts, recorded)


def test_out_of_order_draws_never_pass():
    with pytest.raises(ValueError, match="Out-of-order"):
        verify_lights(
            1102,
            [{"attempt": "2", "outcome": "accepted", "episode": "0"}],
            np.zeros((595, 2)),
        )


def test_illumination_keeps_unobserved_cells_and_axis_order():
    from report.evidence import light_regions

    v = {
        "runs": 4,
        "successes": 1,
        "runs_in_distribution": 3,
        "successes_in_distribution": 1,
        "axes": [
            {
                "lights": [
                    {
                        "cells": {
                            "[1, 2]": {
                                "i": 1,
                                "j": 2,
                                "episodes": 3,
                                "runs": 3,
                                "successes": 1,
                            },
                            "[2, 1]": {
                                "i": 2,
                                "j": 1,
                                "episodes": 1,
                                "runs": 1,
                                "successes": 0,
                            },
                        }
                    }
                ]
            }
        ],
    }
    training = [[0, 0, 0], [0, 0, 1], [0, 3, 0]]
    bins = light_regions(v, training)
    assert len(bins) == 9 and bins[7]["covered"] and not bins[5]["covered"]
    assert bins[0]["rate"] is None and bins[7]["rate"] == 1 / 3
    with pytest.raises(ValueError, match="counts"):
        light_regions(v, list(zip(*training, strict=True)))
    with pytest.raises(ValueError, match="totals"):
        light_regions({**v, "runs_in_distribution": 2}, training)
