"""Synthetic tour generator (fictional band). Everything it produces is synthetic, not real setlists.

`generate_tour(seed=11)` reproduces data/sample_tour.json exactly. Other seeds, tour lengths and drift
strengths give independent tours, so a finding can be checked on many tours instead of one.
"""
from __future__ import annotations

import random

from .data import Show

STAPLES = ["Neon Tides", "Paper Moons", "Glass Summer", "Static Hearts", "Weekend Ghosts", "Slow Parade", "Last Train Home"]
EARLY = ["Cassette Hymn", "Lighthouse", "Blue Tarmac"]  # fade out as the tour goes on
LATE = ["Velvet Alarm", "Salt & Smoke", "Paper Planes"]  # new songs worked in later
CITIES = ["San Diego", "Los Angeles", "Phoenix", "Austin", "Denver", "Seattle", "Portland", "Chicago", "Boston", "New York"]


def generate_tour(seed: int = 11, n_shows: int = 36, drift: float = 0.7) -> list[Show]:
    """`drift` is how strongly early/late songs phase out/in (0 = no drift, rotation is a fixed coin flip)."""
    if n_shows < 2:
        raise ValueError("need at least 2 shows")
    rng = random.Random(seed)
    shows = []
    for i in range(n_shows):
        t = i / (n_shows - 1)
        mid = rng.sample(STAPLES, 5)
        pool = [(s, 1 - t) for s in EARLY] + [(s, t) for s in LATE]
        mid += [s for s, p in pool if rng.random() < 0.15 + drift * p]
        rng.shuffle(mid)
        if i % 9 == 8:
            mid = mid[:-1] + ["Golden Hour Radio"]  # an occasional surprise cover
        songs = ["Open Windows"] + mid + (["Encore Lights"] if t > 0.5 else []) + ["Everyone Sings"]
        shows.append(Show(f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}", CITIES[i % len(CITIES)], tuple(songs)))
    return shows
