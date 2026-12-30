"""Real tour data (saved from setlist.fm) and the backtest on it. Never touches the network."""
from __future__ import annotations

import json
from pathlib import Path

from .carryover import CarryoverModel
from .data import Show
from .ensemble import EnsembleModel
from .markov import MarkovModel
from .model import SetlistModel
from .naive import LastKModel, LastShowModel
from .recency import RecencyModel
from .significance import paired_bootstrap, per_show_overlaps
from .stacked import StackedModel
from .tuning import TunedRecencyModel

CREDIT = "Setlist data from setlist.fm"

# Plain-language names -> model factories. The first one is the reference for the "vs" columns.
REAL_MODELS = {
    "Repeat the last show": LastShowModel,
    "Songs played most in the last 5 shows": LastKModel,
    "Recent shows count more (decay chosen from past shows only)": TunedRecencyModel,
    "Recent shows count more (fixed decay)": RecencyModel,
    "Blend of several recency speeds": EnsembleModel,
    "Learned blend (logistic regression)": StackedModel,
    "Recent shows count more, plus last night's songs": CarryoverModel,
    "Recent shows count more, plus song-to-song order": MarkovModel,
    "Most played over the whole tour so far": SetlistModel,
}


def load_real(path: str | Path) -> dict:
    """Load a saved real tour: {"artist", "tour", "source", "date_fetched", "shows": [...]}, shows sorted by date."""
    raw = json.loads(Path(path).read_text())
    shows = sorted((Show(r["date"], r["city"], tuple(r["songs"])) for r in raw["shows"]), key=lambda s: s.date)
    return {**raw, "shows": shows}


def real_backtest(shows: list[Show], factories: dict | None = None, min_history: int = 5) -> list[dict]:
    """Predict every show from only the earlier ones. Per model: mean share of played songs recovered,
    and its difference from the first model with a 95% bootstrap interval over shows."""
    factories = factories or REAL_MODELS
    scores = {n: per_show_overlaps(shows, m, min_history) for n, m in factories.items()}
    ref = next(iter(scores))
    rows = []
    for name, s in scores.items():
        row = {"model": name, "overlap": sum(s) / len(s), "shows_scored": len(s)}
        if name != ref:
            row.update(paired_bootstrap(s, scores[ref]))
        rows.append(row)
    return rows


def typical_show(shows: list[Show], make, min_history: int = 5) -> dict:
    """The scored show whose overlap is closest to the model's average (not a cherry-picked best or worst).
    Returns the prediction, what was played, and which songs hit or missed."""
    s = per_show_overlaps(shows, make, min_history)
    mean = sum(s) / len(s)
    j = min(range(len(s)), key=lambda k: (abs(s[k] - mean), k))
    i = j + min_history
    actual = shows[i].songs
    predicted = make().fit(shows[:i]).predict(length=len(actual))
    return {
        "date": shows[i].date, "city": shows[i].city, "overlap": s[j], "average": mean,
        "predicted": [(p, p in set(actual)) for p in predicted],
        "actual": [(a, a in set(predicted)) for a in actual],
    }
