"""Learned stacker: logistic regression over per-song recency features.

Instead of hand-picking a decay (RecencyModel), tuning it (TunedRecencyModel) or averaging several
(EnsembleModel), learn how to combine them. Training examples come only from the history: for each
earlier show j, features are computed from shows[:j] and the label is whether the song played at j.
"""
from __future__ import annotations

import math

from .data import Show
from .recency import RecencyModel

DECAYS = (0.5, 0.85, 1.0)


def song_features(shows: list[Show], decays: tuple[float, ...] = DECAYS) -> dict[str, list[float]]:
    """Per-song features from `shows`: recency probability at each decay, and a capped gap since last play."""
    members = [RecencyModel(d).fit(shows) for d in decays]
    n = len(shows)
    last: dict[str, int] = {}
    for i, show in enumerate(shows):
        for s in show.songs:
            last[s] = i
    return {
        s: [m.prob[s] for m in members] + [min(n - 1 - last[s], 10) / 10.0]
        for s in members[0].stats
    }


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def fit_logistic(X: list[list[float]], y: list[float], l2: float = 1.0, epochs: int = 300, lr: float = 0.5) -> list[float]:
    """Batch gradient descent for L2-regularised logistic regression. Returns [bias, w1, ...]."""
    if not X or len(X) != len(y):
        raise ValueError("need equal-length, non-empty X and y")
    d = len(X[0])
    w = [0.0] * (d + 1)
    n = len(X)
    for _ in range(epochs):
        grad = [0.0] * (d + 1)
        for x, t in zip(X, y):
            err = _sigmoid(w[0] + sum(wi * xi for wi, xi in zip(w[1:], x))) - t
            grad[0] += err
            for k, xi in enumerate(x):
                grad[k + 1] += err * xi
        w[0] -= lr * grad[0] / n
        for k in range(1, d + 1):
            w[k] -= lr * (grad[k] / n + l2 * w[k] / n)
    return w


class StackedModel(RecencyModel):
    """Recency-family model whose probabilities come from a logistic regression on recency features."""

    def __init__(self, decays: tuple[float, ...] = DECAYS, min_train: int = 5, l2: float = 1.0):
        super().__init__(decays[0])
        self.decays = tuple(decays)
        self.min_train = min_train
        self.l2 = l2
        self.weights: list[float] | None = None

    def fit(self, shows: list[Show]) -> "StackedModel":
        super().fit(shows)  # stats, avg_len and a plain recency fallback in self.prob
        X: list[list[float]] = []
        y: list[float] = []
        for j in range(self.min_train, len(shows)):
            feats = song_features(shows[:j], self.decays)
            played = set(shows[j].songs)
            for s, f in feats.items():
                X.append(f)
                y.append(1.0 if s in played else 0.0)
        if not X:
            return self  # too little history: stay with plain recency
        self.weights = fit_logistic(X, y, l2=self.l2)
        w = self.weights
        self.prob = {
            s: _sigmoid(w[0] + sum(wi * xi for wi, xi in zip(w[1:], f)))
            for s, f in song_features(shows, self.decays).items()
        }
        return self
