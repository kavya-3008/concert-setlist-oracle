"""Recall-targeted shortlists by split-conformal thresholding.

Top-k overlap needs a set size. A different question a tour manager might ask is "give me a shortlist that
contains at least 90% of what will be played". Here the threshold on a song's play probability is chosen from
the model's own earlier walk-forward folds: every previously played (known) song contributes the probability
it was given before that show, and the threshold is the conformal quantile of those scores, so about
`target` of past played songs would have been included. The shortlist is every known song at or above it.

We measure whether the achieved recall actually lands near the target (coverage) and how long the shortlist
has to be to get there, against a fixed top-k list of the same average length. Songs never seen before
are unreachable by any history-based list and are excluded from recall (same convention as the error analysis).
"""
from __future__ import annotations

import math

from .data import Show
from .synth import generate_tour


def fold_scores(shows: list[Show], make, min_history: int = 5) -> list[tuple[dict[str, float], set[str]]]:
    """Per held-out show: (probability of every known song, the set of known songs actually played)."""
    out = []
    for i in range(min_history, len(shows)):
        model = make().fit(shows[:i])
        probs = {s: model.probability(s) for s in model.stats}
        out.append((probs, {s for s in shows[i].songs if s in probs}))
    if not out:
        raise ValueError("not enough shows to backtest")
    return out


def conformal_threshold(scores: list[float], target: float) -> float:
    """Threshold t such that at least a `target` fraction of calibration scores are >= t
    (finite-sample conformal rank; with too few scores it keeps everything)."""
    if not 0 < target < 1:
        raise ValueError("target must be in (0, 1)")
    if not scores:
        return 0.0
    ordered = sorted(scores)
    k = math.floor((1 - target) * (len(ordered) + 1))  # how many calibration scores may fall below the cut
    return 0.0 if k < 1 else ordered[k - 1]


def shortlist_backtest(folds, target: float, calib_min: int = 8) -> dict[str, float]:
    """Walk forward over `folds`; the threshold for fold i uses only folds before i. Folds with fewer than
    `calib_min` calibration scores are skipped. Returns recall, mean size, and the matched top-k recall."""
    recalls, sizes, matched = [], [], []
    past: list[float] = []
    for probs, played in folds:
        if len(past) >= calib_min and played:
            t = conformal_threshold(past, target)
            chosen = {s for s, p in probs.items() if p >= t}
            recalls.append(len(chosen & played) / len(played))
            sizes.append(len(chosen))
            matched.append((probs, played))
        past.extend(probs[s] for s in played)
    if not recalls:
        raise ValueError("not enough calibration data")
    k = max(1, round(sum(sizes) / len(sizes)))
    topk = []
    for probs, played in matched:
        top = sorted(probs, key=lambda s: (-probs[s], s))[:k]
        topk.append(len(set(top) & played) / len(played))
    return {"recall": sum(recalls) / len(recalls), "size": sum(sizes) / len(sizes),
            "topk_recall": sum(topk) / len(topk), "k": k, "n": len(recalls)}


def shortlist_across_tours(make, targets, seeds, n_shows: int = 36, drift: float = 0.7) -> dict[float, dict[str, list[float]]]:
    """Per target: per-tour recall, size and matched top-k recall (index i is the same tour in each list)."""
    out = {t: {"recall": [], "size": [], "topk_recall": []} for t in targets}
    for seed in seeds:
        folds = fold_scores(generate_tour(seed=seed, n_shows=n_shows, drift=drift), make)
        for t in targets:
            r = shortlist_backtest(folds, t)
            for key in out[t]:
                out[t][key].append(r[key])
    return out
