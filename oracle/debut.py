"""Debut-aware recency: judge each song over the shows since it first appeared.

`RecencyModel` divides a song's decayed plays by the decayed weight of *every* past show, so a song
worked in recently is scored as if it had been absent (a miss) for the whole earlier tour. Here the
denominator only covers shows from the song's first appearance on, plus `prior` pseudo-shows of
absence so a song seen once cannot jump straight to probability 1. `prior=inf` would be a hard
zero; large values approach plain recency's treatment of rare songs.
"""
from __future__ import annotations

from .data import Show
from .recency import RecencyModel


class DebutRecencyModel(RecencyModel):
    def __init__(self, decay: float = 0.85, prior: float = 2.0):
        if prior < 0:
            raise ValueError("prior must be >= 0")
        super().__init__(decay)
        self.prior = prior

    def fit(self, shows: list[Show]) -> "DebutRecencyModel":
        super().fit(shows)
        n = len(shows)
        weights = [self.decay ** (n - 1 - i) for i in range(n)]
        for song in self.stats:
            first = next(i for i, sh in enumerate(shows) if song in sh.songs)
            plays = sum(w for w, sh in zip(weights[first:], shows[first:]) if song in sh.songs)
            self.prob[song] = plays / (sum(weights[first:]) + self.prior)
        return self
