"""Ranking quality of each model's song scores: average precision and ROC AUC per held-out show.

Overlap fixes the set size to the true length and counts hits, Brier and log loss judge calibration.
Neither answers "how well does the model order all candidate songs by how likely they are?", which is
what matters when the set size is unknown or the list is read as a ranked shortlist. Here every
held-out show ranks the songs seen so far by `probability(song)`; the played songs are the positives.
Ties get the average rank so a model that outputs equal scores is not rewarded for list order.
Higher is better for both metrics.
"""
from __future__ import annotations

from .data import Show
from .synth import generate_tour


def _tie_groups(scored):
    """Sort (score, label) pairs by descending score and group equal scores."""
    ordered = sorted(scored, key=lambda t: -t[0])
    groups, i = [], 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        groups.append(ordered[i:j])
        i = j
    return groups


def average_precision(scored) -> float:
    """Mean precision at each positive's rank. Every positive in a group of tied scores gets the precision
    measured at the end of that group, so all-tied scores give the base rate (no credit for list order)."""
    scored = list(scored)
    n_pos = sum(1 for _, y in scored if y)
    if n_pos == 0:
        raise ValueError("no positives to rank")
    seen = hits = 0
    total = 0.0
    for g in _tie_groups(scored):
        pos = sum(1 for _, y in g if y)
        seen += len(g)
        hits += pos
        total += pos * hits / seen
    return total / n_pos


def roc_auc(scored) -> float:
    """Probability a random played song outscores a random unplayed one (ties count half)."""
    scored = list(scored)
    n_pos = sum(1 for _, y in scored if y)
    n_neg = len(scored) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("need both played and unplayed songs")
    neg_below = 0
    total = 0.0
    # walk ascending so we know how many negatives lie strictly below each group
    for g in reversed(_tie_groups(scored)):
        pos = sum(1 for _, y in g if y)
        neg = len(g) - pos
        total += pos * (neg_below + neg / 2)
        neg_below += neg
    return total / (n_pos * n_neg)


def show_rankings(shows: list[Show], make, min_history: int = 5) -> list[dict[str, float]]:
    """Per held-out show: AP and AUC of the model's ranking of every song seen so far."""
    out = []
    for i in range(min_history, len(shows)):
        model = make().fit(shows[:i])
        actual = set(shows[i].songs)
        scored = [(model.probability(s), s in actual) for s in model.stats]
        pos = sum(y for _, y in scored)
        if pos == 0 or pos == len(scored):
            continue  # nothing to rank (no known song played, or every known song played)
        out.append({"ap": average_precision(scored), "auc": roc_auc(scored)})
    if not out:
        raise ValueError("not enough shows to backtest")
    return out


def ranking_scores(factories: dict, seeds, metric: str = "ap", n_shows: int = 36, drift: float = 0.7,
                   min_history: int = 5) -> dict[str, list[float]]:
    """Mean per-show metric per tour for each model (index i is the same tour for all models)."""
    if metric not in ("ap", "auc"):
        raise ValueError("metric must be 'ap' or 'auc'")
    out: dict[str, list[float]] = {name: [] for name in factories}
    for seed in seeds:
        shows = generate_tour(seed=seed, n_shows=n_shows, drift=drift)
        for name, make in factories.items():
            r = show_rankings(shows, make, min_history)
            out[name].append(sum(x[metric] for x in r) / len(r))
    return out
