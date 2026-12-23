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


ROTATING = [f"Rotation Song {i:02d}" for i in range(1, 15)]


def generate_rotating_tour(seed: int = 1, n_shows: int = 36, rest: float = 0.8, n_play: int = 6) -> list[Show]:
    """Synthetic tour for a band that deliberately rests songs (fictional, not real setlists).

    A fixed opener and closer plus `n_play` of 14 rotating songs per show. A rotating song played at the
    previous show has its draw weight cut by `rest` (0 = no memory, 1 = never repeated back to back).
    No drift: long-run rates are equal, so the only exploitable structure is night-to-night carry-over.
    """
    if n_shows < 2:
        raise ValueError("need at least 2 shows")
    if not 0 <= rest <= 1:
        raise ValueError("rest must be in [0, 1]")
    if not 0 < n_play <= len(ROTATING):
        raise ValueError("n_play out of range")
    rng = random.Random(seed)
    shows, last = [], set()
    for i in range(n_shows):
        weights = {s: (1 - rest if s in last else 1.0) for s in ROTATING}
        chosen = []
        for _ in range(n_play):  # weighted draw without replacement
            pool = [s for s in ROTATING if s not in chosen]
            x = rng.random() * sum(weights[s] for s in pool)
            for s in pool:
                x -= weights[s]
                if x <= 0:
                    break
            chosen.append(s)
        last = set(chosen)
        songs = ("Open Windows", *chosen, "Everyone Sings")
        shows.append(Show(f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}", CITIES[i % len(CITIES)], songs))
    return shows


def generate_cyclic_tour(seed: int = 1, n_shows: int = 36, period: int = 3, noise: float = 0.1, n_play: int = 6) -> list[Show]:
    """Synthetic tour for a band that cycles through `period` setlist templates (fictional, not real).

    Each template is a fixed subset of `n_play` of 14 rotating songs, used in turn (A, B, C, A, ...).
    Every slot is then perturbed: each song is swapped for a random other rotating song with
    probability `noise` (0 = exact repeats). No drift; the only structure is the cycle.
    """
    if n_shows < 2:
        raise ValueError("need at least 2 shows")
    if period < 1:
        raise ValueError("period must be >= 1")
    if not 0 <= noise <= 1:
        raise ValueError("noise must be in [0, 1]")
    if not 0 < n_play < len(ROTATING):
        raise ValueError("n_play out of range")
    rng = random.Random(seed)
    templates = [rng.sample(ROTATING, n_play) for _ in range(period)]
    shows = []
    for i in range(n_shows):
        chosen: list[str] = []
        for s in templates[i % period]:
            if rng.random() < noise:
                s = rng.choice([r for r in ROTATING if r not in chosen and r not in templates[i % period]] or [s])
            chosen.append(s)
        rng.shuffle(chosen)
        songs = ("Open Windows", *chosen, "Everyone Sings")
        shows.append(Show(f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}", CITIES[i % len(CITIES)], songs))
    return shows


def generate_shift_tour(seed: int = 1, n_shows: int = 36, shift_at: int = 18, n_play: int = 6, overlap: int = 2, pool_size: int = 8) -> list[Show]:
    """Synthetic tour with one abrupt setlist overhaul, e.g. a new tour leg (fictional, not real).

    Before `shift_at` each show draws `n_play` songs from one pool of `pool_size` rotating songs; from
    `shift_at` on, from a second pool sharing only `overlap` songs with the first. Fixed opener/closer.
    No gradual drift: the only structure is the single change point.
    """
    if n_shows < 2:
        raise ValueError("need at least 2 shows")
    if not 0 < shift_at < n_shows:
        raise ValueError("shift_at must fall inside the tour")
    if not 0 < n_play <= pool_size:
        raise ValueError("n_play must be in (0, pool_size]")
    if not 0 <= overlap <= pool_size or 2 * pool_size - overlap > len(ROTATING):
        raise ValueError("overlap/pool_size out of range")
    rng = random.Random(seed)
    songs_all = rng.sample(ROTATING, 2 * pool_size - overlap)
    pool_a = songs_all[:pool_size]
    pool_b = songs_all[pool_size - overlap :]  # shares the last `overlap` songs of pool A
    shows = []
    for i in range(n_shows):
        chosen = rng.sample(pool_a if i < shift_at else pool_b, n_play)
        songs = ("Open Windows", *chosen, "Everyone Sings")
        shows.append(Show(f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}", CITIES[i % len(CITIES)], songs))
    return shows
