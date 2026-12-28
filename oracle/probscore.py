"""Probability quality leaderboard: Brier score and log loss of each model's per-song play probabilities.

The overlap backtest only checks the top-k ranking. Two models can pick the same songs yet give very
different probabilities, which matters for set-size selection and for "how likely is this song" claims.
Here every model that exposes `probability(song)` is scored on every (held-out show, candidate song)
pair, per tour, so `compare_across_tours` can test differences (for losses, negative diff is better).
"""
from __future__ import annotations

import math

from .data import Show
from .synth import generate_tour

EPS = 1e-3


def log_loss(pairs, eps: float = EPS) -> float:
    """Mean negative log likelihood; probabilities are clipped to [eps, 1 - eps] so a 0 is not infinite."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("no (probability, outcome) pairs")
    total = 0.0
    for p, y in pairs:
        p = min(max(p, eps), 1 - eps)
        total -= math.log(p if y else 1 - p)
    return total / len(pairs)


def tour_losses(shows: list[Show], make, min_history: int = 5) -> dict[str, float]:
    """Brier and log loss of one model on one tour (candidates = songs seen before each held-out show)."""
    from .calibration import brier, probability_pairs

    pairs = list(probability_pairs(shows, make, min_history))
    return {"brier": brier(pairs), "log_loss": log_loss(pairs)}


def probability_scores(factories: dict, seeds, metric: str = "brier", n_shows: int = 36, drift: float = 0.7,
                       min_history: int = 5) -> dict[str, list[float]]:
    """Per-tour loss for each model (index i is the same tour for all models)."""
    if metric not in ("brier", "log_loss"):
        raise ValueError("metric must be 'brier' or 'log_loss'")
    out: dict[str, list[float]] = {name: [] for name in factories}
    for seed in seeds:
        shows = generate_tour(seed=seed, n_shows=n_shows, drift=drift)
        for name, make in factories.items():
            out[name].append(tour_losses(shows, make, min_history)[metric])
    return out
