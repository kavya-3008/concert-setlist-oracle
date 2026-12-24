"""Shrunk recency: pull each song's decayed play rate toward its own all-time play rate.

Decayed weights give an effective sample of only about 1 / (1 - decay) shows (6.7 at 0.85), so a song's
recent rate is noisy. Adding `strength` pseudo-shows played at the song's long-run rate (its plain play
rate over the whole history) is a Beta-prior style shrinkage: p = (decayed_count + s * rate) / (weight + s).
Strength 0 is plain recency; a large strength approaches the frequency model. (Shrinking toward one
shared rate instead would be a monotone transform of recency and could never change the ranking.)
"""
from __future__ import annotations

from .data import Show
from .recency import RecencyModel


class ShrunkRecencyModel(RecencyModel):
    def __init__(self, decay: float = 0.85, strength: float = 2.0):
        super().__init__(decay)
        if strength < 0:
            raise ValueError("strength must be non-negative")
        self.strength = strength

    def fit(self, shows: list[Show]) -> "ShrunkRecencyModel":
        super().fit(shows)
        n = len(shows)
        total = sum(self.decay ** (n - 1 - i) for i in range(n))
        self.prob = {
            s: (p * total + self.strength * self.stats[s].play_rate) / (total + self.strength)
            for s, p in self.prob.items()
        }
        return self
