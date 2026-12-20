"""Paired percentile bootstrap of the change in success rate, without Monte Carlo error."""

from collections import Counter
from functools import lru_cache


@lru_cache(maxsize=256)
def quantiles(gains, losses, ties):
    """Count the empirical outcomes of drawing n matched starts with replacement."""
    counts = (losses, ties, gains)
    if any(type(x) is not int or x < 0 for x in counts):
        raise ValueError("Paired outcome counts must be non-negative integers")
    n = sum(counts)
    if not n:
        return None, None
    # A selected trial contributes -1, 0 or +1. Keep integer multiplicities,
    # so thresholds exactly on a step of the discrete CDF are unambiguous.
    masses = {0: 1}
    for _ in range(n):
        new = Counter()
        for total, count in masses.items():
            for delta, multiplicity in enumerate(counts, start=-1):
                if multiplicity:
                    new[total + delta] += multiplicity * count
        masses = new
    denominator = n**n
    if sum(masses.values()) != denominator:
        raise ValueError("Incomplete matched bootstrap")
    answer = []
    cumulative = 0
    for delta, count in sorted(masses.items()):
        cumulative += count
        for q in (1, 39)[len(answer) :]:
            if 40 * cumulative >= q * denominator:
                answer.append(delta / n)
    return tuple(answer)


def paired_range(group):
    """Use all matched trials, including shared wins and shared failures."""
    gains, losses = group["gained"], group["lost"]
    both, neither = group["both_succeeded"], group["both_failed"]
    n = gains + losses + both + neither
    if (
        group["baseline"]["successes"] != both + losses
        or group["candidate"]["successes"] != both + gains
        or group["baseline"]["trials"] != n
        or group["candidate"]["trials"] != n
        or group["rate_change"] != ((gains - losses) / n if n else None)
    ):
        raise ValueError("Paired outcomes and successes disagree")
    low, high = quantiles(gains, losses, both + neither)
    return dict(low=low, high=high)
