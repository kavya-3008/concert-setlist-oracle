"""Naive floor baselines: how much does any statistical model add over copying recent shows?

`LastShowModel` predicts tonight's set is a repeat of the previous show. `LastKModel` gives each song
the fraction of the last k shows it appeared in (an unweighted window, unlike the exponential decay of
`RecencyModel`). Both keep `SetlistModel` stats so ordering and set length work as elsewhere. Ties in
probability are broken by overall play rate so the pick is deterministic and sensible.
"""
from __future__ import annotations

from .data import Show
from .recency import RecencyModel


class LastKModel(RecencyModel):
    def __init__(self, k: int = 5):
        super().__init__()
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k

    def fit(self, shows: list[Show]) -> "LastKModel":
        super().fit(shows)
        window = shows[-self.k :]
        # Tiny play-rate term only breaks ties between songs with equal window counts.
        self.prob = {
            s: sum(s in sh.songs for sh in window) / len(window) + 1e-6 * st.play_rate for s, st in self.stats.items()
        }
        return self


class LastShowModel(LastKModel):
    def __init__(self):
        super().__init__(k=1)
