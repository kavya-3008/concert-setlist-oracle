"""Change-point recency model: restart the history when the setlist is overhauled.

Fixed-decay recency forgets slowly: after an abrupt change (a new tour leg) the old songs keep
outweighing the new ones for many shows. This model scans the history in order, predicts each show from
the current segment, and starts a new segment when `patience` consecutive shows overlap the prediction
by less than `threshold` (as a fraction of the show). The final fit is a RecencyModel on the segment only.
"""
from __future__ import annotations

from .data import Show
from .recency import RecencyModel


def find_segment_start(shows: list[Show], threshold: float, patience: int, decay: float, min_segment: int) -> int:
    start, misses = 0, 0
    for i in range(len(shows)):
        if i - start < min_segment:
            continue
        m = RecencyModel(decay).fit(shows[start:i])
        n = len(shows[i].songs)
        hit = len(set(shows[i].songs) & set(m.predict(length=n))) / n
        misses = misses + 1 if hit < threshold else 0
        if misses >= patience:
            start, misses = i - patience + 1, 0
    return start


class ChangePointModel(RecencyModel):
    def __init__(self, decay: float = 0.85, threshold: float = 0.6, patience: int = 2, min_segment: int = 3):
        super().__init__(decay)
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        if patience < 1 or min_segment < 1:
            raise ValueError("patience and min_segment must be at least 1")
        self.threshold, self.patience, self.min_segment = threshold, patience, min_segment
        self.segment_start = 0

    def fit(self, shows: list[Show]) -> "ChangePointModel":
        self.segment_start = find_segment_start(shows, self.threshold, self.patience, self.decay, self.min_segment)
        super().fit(shows[self.segment_start :])
        return self
