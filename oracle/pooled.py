"""Pooled carry-over: one shared "repeat factor" instead of a noisy per-song estimate.

`CarryoverModel` fits P(play | played last show) separately for every song, from ~35 transitions
each. Here a single pair of multipliers is shared by all songs: `f_in` (song was in the previous
show) and `f_out` (it was not). Each is the ratio of observed plays to the plays the song's
overall rate predicts, pooled over all songs and transitions and weighted by base*(1-base) so
near-certain staples (which carry no information about rest) get no say. With no night-to-night
memory both factors are about 1 and the model collapses to recency, so it needs no model selection.
"""
from __future__ import annotations

from .data import Show
from .recency import RecencyModel


class PooledCarryoverModel(RecencyModel):
    def __init__(self, decay: float = 0.85):
        super().__init__(decay)
        self.f_in = 1.0
        self.f_out = 1.0

    def fit(self, shows: list[Show]) -> "PooledCarryoverModel":
        super().fit(shows)
        recency = dict(self.prob)
        rate = {s: st.play_rate for s, st in self.stats.items()}
        hits = {True: 0.0, False: 0.0}
        expect = {True: 0.0, False: 0.0}
        for prev, cur in zip(shows, shows[1:]):
            pset, cset = set(prev.songs), set(cur.songs)
            for s, r in rate.items():
                w = r * (1 - r)
                if w <= 0:
                    continue
                state = s in pset
                hits[state] += w * (s in cset)
                expect[state] += w * r
        self.f_in = hits[True] / expect[True] if expect[True] else 1.0
        self.f_out = hits[False] / expect[False] if expect[False] else 1.0
        last = set(shows[-1].songs)
        self.prob = {s: min(1.0, p * (self.f_in if s in last else self.f_out)) for s, p in recency.items()}
        return self
