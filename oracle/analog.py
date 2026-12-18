"""Analog forecasting: find past shows that looked like the latest one and predict what came next.

If a band cycles through a few setlist templates (A, B, C, A, B, C, ...), neither recency nor
carry-over sees it, because the best guide to tonight is the show that followed the last time the tour
was in the same phase. `AnalogModel` weights every earlier transition (show j -> show j+1) by how
similar show j is to the latest show (Jaccard similarity raised to `sharpness`), averages the
successors' song sets, and blends that with the recency probability. With no cycle, similarities are
nearly flat, the analog estimate is just a plain average, and the blend stays close to recency.
"""
from __future__ import annotations

from .data import Show
from .recency import RecencyModel


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


class AnalogModel(RecencyModel):
    def __init__(self, decay: float = 0.85, blend: float = 0.5, sharpness: float = 4.0):
        super().__init__(decay)
        if not 0 <= blend <= 1:
            raise ValueError("blend must be in [0, 1]")
        self.blend = blend
        self.sharpness = sharpness
        self.analog: dict[str, float] = {}

    def fit(self, shows: list[Show]) -> "AnalogModel":
        super().fit(shows)
        recency = dict(self.prob)
        self.analog = dict(recency)
        if len(shows) >= 2:
            last = set(shows[-1].songs)
            weights = [jaccard(set(shows[j].songs), last) ** self.sharpness for j in range(len(shows) - 1)]
            total = sum(weights)
            if total > 0:
                self.analog = {
                    s: sum(w for w, nxt in zip(weights, shows[1:]) if s in nxt.songs) / total for s in recency
                }
        self.prob = {s: (1 - self.blend) * recency[s] + self.blend * self.analog[s] for s in recency}
        return self
