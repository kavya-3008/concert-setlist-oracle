"""Regime-adaptive model: pick recency or carry-over from the history alone (no leakage).

Carry-over wins when a band rests songs, recency wins when songs drift in and out of rotation.
`SelectedModel` runs an inner walk-forward over the training shows, scores each candidate by mean
song overlap, and uses the better one for the next prediction. Ties go to the first candidate (recency).
"""
from __future__ import annotations

from .carryover import CarryoverModel
from .data import Show
from .recency import RecencyModel


def inner_overlap(shows: list[Show], make, min_history: int = 5) -> float:
    """Walk-forward mean song overlap of `make()` within `shows`."""
    scores = []
    for i in range(min_history, len(shows)):
        actual = shows[i].songs
        pred = make().fit(shows[:i]).predict(length=len(actual))
        scores.append(len(set(actual) & set(pred)) / len(actual))
    return sum(scores) / len(scores)


class SelectedModel(RecencyModel):
    """Refits the best candidate (by inner walk-forward) at every fit. `choice` records which won."""

    def __init__(self, candidates: dict | None = None, min_history: int = 5, margin: float = 0.0):
        super().__init__()
        self.candidates = candidates or {"recency": RecencyModel, "carry-over": CarryoverModel}
        self.min_history = min_history
        self.margin = margin  # a challenger must beat the first candidate by this much
        self.choice = next(iter(self.candidates))

    def fit(self, shows: list[Show]) -> "SelectedModel":
        names = list(self.candidates)
        self.choice = names[0]
        if len(shows) > self.min_history + 2:
            best = inner_overlap(shows, self.candidates[names[0]], self.min_history)
            for n in names[1:]:
                s = inner_overlap(shows, self.candidates[n], self.min_history)
                if s > best + self.margin:
                    best, self.choice = s, n
        fitted = self.candidates[self.choice]().fit(shows)
        for attr, val in vars(fitted).items():
            setattr(self, attr, val)
        return self
