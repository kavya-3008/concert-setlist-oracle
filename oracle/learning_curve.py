"""Cold-start study: how much history does each model need before it is worth trusting?

Every show after `min_history` is predicted from all earlier shows, so the history size is the number
of shows seen. Overlap is averaged over many independent tours and reported in history-size buckets.
Note that on drifting tours history size is also tour position, so a bucket mixes "more data" with
"later in the drift"; compare models within a bucket, not a bucket's level across buckets.
"""
from __future__ import annotations

from .synth import generate_tour


def _overlap(model, show) -> float:
    pred = model.predict(length=len(show.songs))
    return len(set(show.songs) & set(pred)) / len(show.songs)


def learning_curve(factories: dict, seeds, buckets, n_shows: int = 36, drift: float = 0.7, min_history: int = 2) -> dict[str, list[float]]:
    """Mean overlap per history-size bucket, per model.

    `buckets` is a list of (lo, hi) inclusive history sizes, e.g. [(2, 4), (5, 9)]. Returns
    {model: [mean overlap in bucket 0, ...]}; a bucket with no folds raises ValueError.
    """
    if min_history < 1:
        raise ValueError("min_history must be at least 1")
    sums = {n: [0.0] * len(buckets) for n in factories}
    counts = [0] * len(buckets)
    for seed in seeds:
        shows = generate_tour(seed=seed, n_shows=n_shows, drift=drift)
        for i in range(min_history, len(shows)):
            hit = [b for b, (lo, hi) in enumerate(buckets) if lo <= i <= hi]
            if not hit:
                continue
            b = hit[0]
            counts[b] += 1
            for name, make in factories.items():
                sums[name][b] += _overlap(make().fit(shows[:i]), shows[i])
    if 0 in counts:
        raise ValueError(f"no folds fall in bucket {buckets[counts.index(0)]}")
    return {n: [s / c for s, c in zip(v, counts)] for n, v in sums.items()}
