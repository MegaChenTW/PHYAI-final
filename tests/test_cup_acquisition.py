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
