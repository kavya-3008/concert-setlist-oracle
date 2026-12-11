"""Decayed-position ordering: order the chosen songs by recency-weighted mean slot, not all-time mean slot."""
from __future__ import annotations

from collections import defaultdict

from .data import Show
from .recency import RecencyModel


class DecayedPositionModel(RecencyModel):
    """Song selection is identical to RecencyModel; only the ordering changes.

    A song's typical slot may drift over a tour (a song moves from opener to mid-set), so the
    normalized position is averaged with the same exponential weights used for play probability.
    """

    def __init__(self, decay: float = 0.85, pos_decay: float | None = None):
        super().__init__(decay)
        self.pos_decay = decay if pos_decay is None else pos_decay
        self.decayed_pos: dict[str, float] = {}

    def fit(self, shows: list[Show]) -> "DecayedPositionModel":
        super().fit(shows)
        n = len(shows)
        num: dict[str, float] = defaultdict(float)
        den: dict[str, float] = defaultdict(float)
        for i, show in enumerate(shows):
            w = self.pos_decay ** (n - 1 - i)
            last = max(len(show.songs) - 1, 1)
            for j, song in enumerate(show.songs):
                num[song] += w * j / last
                den[song] += w
        self.decayed_pos = {s: num[s] / den[s] for s in num}
        return self

    def predict(self, length: int | None = None) -> list[str]:
        length = length or round(self.avg_len)
        ranked = sorted(self.prob, key=lambda s: (-self.prob[s], s))[:length]
        return sorted(ranked, key=lambda s: (self.decayed_pos[s], s))
