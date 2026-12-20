"""Check the discrete paired bootstrap against every resample of small cohorts."""

from itertools import product

import pytest

from report.paired import paired_range, quantiles
from scripts.cup_eval.pairing import outcomes


@pytest.mark.parametrize(
    "values",
    [(-1,), (1, 1, 1), (0, 0, 0, 0), (-1, 1, 1), (0, 1, 0, -1, 1), (1, 0, 1, 0, 1, 1)],
)
def test_discrete_bootstrap_agrees_with_enumeration(values):
    n = len(values)
    direct = sorted(sum(s) / n for s in product(values, repeat=n))
    expected = [direct[(q * len(direct) - 1) // 40] for q in (1, 39)]
    assert quantiles(values.count(1), values.count(-1), values.count(0)) == tuple(
        expected
    )


def test_pair_integrity_and_empty_groups():
    assert paired_range(outcomes([])) == dict(low=None, high=None)
    result = outcomes(
        [(True, False)] * 3
        + [(False, True)] * 6
        + [(True, True)] * 2
        + [(False, False)] * 21
    )
    assert paired_range(result) == dict(
        zip(("low", "high"), quantiles(6, 3, 23), strict=True)
    )
    result["both_succeeded"] = 1
    with pytest.raises(ValueError, match="disagree"):
        paired_range(result)
    with pytest.raises(ValueError, match="integers"):
        quantiles(-1, 1, 10)
