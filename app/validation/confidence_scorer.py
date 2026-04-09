from typing import List


def score(supported: List[str], unsupported: List[str], flagged: List[str]) -> float:
    total = len(supported) + len(unsupported)
    if total == 0:
        return 0.5   # no claims found — neutral
    base  = len(supported) / total
    penalty = 0.1 * len(flagged)
    return round(max(0.0, min(1.0, base - penalty)), 3)
