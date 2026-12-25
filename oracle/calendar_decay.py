"""Calendar-time recency: decay by days elapsed, not by number of shows.

Real tours have days off and multi-week breaks, so "the last 5 shows" can span a week or three months.
`CalendarRecencyModel` weights a show by `0.5 ** (days_before_last_show / half_life)`. (Measuring from the
date of the show being predicted instead would scale every weight by the same factor and cancel after
normalizing, so it cannot change a prediction.) `generate_gapped_tour` makes synthetic tours (fictional) with irregular gaps whose
setlist drift follows either the calendar ("day") or the show count ("show"), so the two clocks can be
compared fairly.
"""
from __future__ import annotations

import random
from datetime import date, timedelta

from .data import Show
from .model import SetlistModel
from .recency import RecencyModel
from .synth import CITIES, EARLY, LATE, STAPLES


def _days(d: str) -> int:
    return date.fromisoformat(d).toordinal()


class CalendarRecencyModel(RecencyModel):
    def __init__(self, half_life_days: float = 4.0):
        if half_life_days <= 0:
            raise ValueError("half_life_days must be positive")
        super().__init__()
        self.half_life_days = half_life_days

    def fit(self, shows: list[Show]) -> "CalendarRecencyModel":
        SetlistModel.fit(self, shows)
        ref = _days(shows[-1].date)
        weights = [0.5 ** (max(ref - _days(s.date), 0) / self.half_life_days) for s in shows]
        total = sum(weights)
        self.prob = {
            song: sum(w for w, s in zip(weights, shows) if song in s.songs) / total for song in self.stats
        }
        return self


def generate_gapped_tour(seed: int = 1, n_shows: int = 36, drift: float = 0.7, drift_clock: str = "day", break_prob: float = 0.3) -> list[Show]:
    """Same band as `generate_tour` but with irregular dates: each gap is 1 day, or with `break_prob` 2-14 days.

    `drift_clock` "day" ties the early/late phase-in to elapsed calendar days, "show" to show index.
    """
    if n_shows < 2:
        raise ValueError("need at least 2 shows")
    if drift_clock not in ("day", "show"):
        raise ValueError("drift_clock must be 'day' or 'show'")
    if not 0 <= break_prob <= 1:
        raise ValueError("break_prob must be in [0, 1]")
    rng = random.Random(seed)
    offsets = [0]
    for _ in range(n_shows - 1):
        offsets.append(offsets[-1] + (rng.randint(2, 14) if rng.random() < break_prob else 1))
    start = date(2026, 1, 1)
    shows = []
    for i, off in enumerate(offsets):
        t = off / offsets[-1] if drift_clock == "day" else i / (n_shows - 1)
        mid = rng.sample(STAPLES, 5)
        pool = [(s, 1 - t) for s in EARLY] + [(s, t) for s in LATE]
        mid += [s for s, p in pool if rng.random() < 0.15 + drift * p]
        rng.shuffle(mid)
        songs = ["Open Windows"] + mid + (["Encore Lights"] if t > 0.5 else []) + ["Everyone Sings"]
        shows.append(Show((start + timedelta(days=off)).isoformat(), CITIES[i % len(CITIES)], tuple(songs)))
    return shows


def gapped_scores(factories: dict, seeds, drift_clock: str, break_prob: float = 0.3, n_shows: int = 36, min_history: int = 5) -> dict[str, list[float]]:
    """Mean overlap per gapped tour for each model; index i is the same tour (pair with compare_across_tours)."""
    from .significance import per_show_overlaps

    out: dict[str, list[float]] = {name: [] for name in factories}
    for seed in seeds:
        shows = generate_gapped_tour(seed=seed, n_shows=n_shows, drift_clock=drift_clock, break_prob=break_prob)
        for name, make in factories.items():
            s = per_show_overlaps(shows, make, min_history)
            out[name].append(sum(s) / len(s))
    return out
