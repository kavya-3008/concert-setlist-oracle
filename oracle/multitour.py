"""Do the single-tour findings hold up across many independent synthetic tours?

One 36-show tour gives ~31 folds and intervals of about +/-2-3 points, so most model comparisons are
undecided. Here each model is backtested on many generated tours and compared to a reference per tour
(paired on identical folds); the interval resamples whole tours, which are independent by construction.
"""
from __future__ import annotations

import random

from .significance import per_show_overlaps
from .synth import generate_tour


def tour_scores(factories: dict, seeds, n_shows: int = 36, drift: float = 0.7, min_history: int = 5) -> dict[str, list[float]]:
    """Mean overlap per tour for each model; index i of every list is the same tour."""
    out: dict[str, list[float]] = {name: [] for name in factories}
    for seed in seeds:
        shows = generate_tour(seed=seed, n_shows=n_shows, drift=drift)
        for name, make in factories.items():
            s = per_show_overlaps(shows, make, min_history)
            out[name].append(sum(s) / len(s))
    return out


def compare_across_tours(scores: dict[str, list[float]], reference: str, n_boot: int = 2000, seed: int = 0) -> dict[str, dict[str, float]]:
    """Per model: mean paired difference vs reference (fraction), bootstrap 95% interval over tours, win rate."""
    if reference not in scores:
        raise KeyError(reference)
    ref = scores[reference]
    out = {}
    for name, s in scores.items():
        if name == reference:
            continue
        diffs = [a - b for a, b in zip(s, ref)]
        n = len(diffs)
        rng = random.Random(seed)
        means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
        lo, hi = means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]
        out[name] = {"diff": sum(diffs) / n, "lo": lo, "hi": hi, "significant": lo > 0 or hi < 0,
                     "win_rate": sum(d > 0 for d in diffs) / n, "n_tours": n}
    return out


def sizing_scores(size_fns: dict, seeds, n_shows: int = 36, drift: float = 0.7, min_history: int = 5) -> dict[str, list[float]]:
    """Mean F1 per tour for each set-size rule (no true length used); index i is the same tour.

    Each size_fn takes (history, fitted RecencyModel) and returns how many songs to predict.
    Pair the result with compare_across_tours to test a rule against a reference rule.
    """
    from .decision import per_show_f1

    out: dict[str, list[float]] = {name: [] for name in size_fns}
    for seed in seeds:
        shows = generate_tour(seed=seed, n_shows=n_shows, drift=drift)
        for name, fn in size_fns.items():
            s = per_show_f1(shows, fn, min_history)
            out[name].append(sum(s) / len(s))
    return out


def surprise_lifts(rankers: dict, seeds, n_shows: int = 36, drift: float = 0.7, k: int = 5) -> dict[str, list[float]]:
    """Per tour, each surprise ranker's precision@k minus the random-pick base rate (fraction).

    A "Random pick" series of zeros is included as the reference, so compare_across_tours(..., "Random pick")
    tests whether a rule beats picking a rotating song at random. Index i is the same tour for every rule.
    """
    from .surprise import surprise_backtest

    out: dict[str, list[float]] = {name: [] for name in rankers}
    out["Random pick"] = []
    for seed in seeds:
        shows = generate_tour(seed=seed, n_shows=n_shows, drift=drift)
        for name, fn in rankers.items():
            r = surprise_backtest(shows, fn, k=k)
            out[name].append(r["precision"] - r["base_rate"])
        out["Random pick"].append(0.0)
    return out


def calibrated_sizing_scores(seeds, n_shows: int = 36, drift: float = 0.7) -> dict[str, list[float]]:
    """Mean F1 per tour of expected-F1 sizing on raw vs isotonic-recalibrated probabilities, plus size bias.

    Both rules are scored on the identical folds of each tour (the recalibrated one needs a warm-up, so
    both skip it). Keys: "Raw", "Recalibrated" (F1) and "Raw bias", "Recalibrated bias" (songs over true size).
    """
    from .calibrated_size import calibrated_vs_raw_f1

    out: dict[str, list[float]] = {"Raw": [], "Recalibrated": [], "Raw bias": [], "Recalibrated bias": []}
    for seed in seeds:
        r = calibrated_vs_raw_f1(generate_tour(seed=seed, n_shows=n_shows, drift=drift))
        out["Raw"].append(sum(r["raw_f1"]) / r["n"])
        out["Recalibrated"].append(sum(r["cal_f1"]) / r["n"])
        out["Raw bias"].append(r["raw_bias"])
        out["Recalibrated bias"].append(r["cal_bias"])
    return out


def rotation_sweep(factories: dict, rests, seeds, reference: str, n_shows: int = 36, min_history: int = 5) -> dict[float, dict]:
    """Backtest models on rotating-tour regimes of increasing rest strength (see synth.generate_rotating_tour).

    Returns {rest: {"reference_mean": mean overlap of the reference, "models": compare_across_tours(...)}}.
    """
    from .synth import generate_rotating_tour

    out = {}
    for rest in rests:
        scores: dict[str, list[float]] = {name: [] for name in factories}
        for seed in seeds:
            shows = generate_rotating_tour(seed=seed, n_shows=n_shows, rest=rest)
            for name, make in factories.items():
                s = per_show_overlaps(shows, make, min_history)
                scores[name].append(sum(s) / len(s))
        ref = scores[reference]
        out[rest] = {"reference_mean": sum(ref) / len(ref), "models": compare_across_tours(scores, reference)}
    return out


def cyclic_sweep(factories: dict, noises, seeds, reference: str, period: int = 3, n_shows: int = 36, min_history: int = 5) -> dict[float, dict]:
    """Backtest models on cyclic-template tours (see synth.generate_cyclic_tour) at several noise levels.

    Returns {noise: {"reference_mean": mean overlap of the reference, "models": compare_across_tours(...)}}.
    """
    from .synth import generate_cyclic_tour

    out = {}
    for noise in noises:
        scores: dict[str, list[float]] = {name: [] for name in factories}
        for seed in seeds:
            shows = generate_cyclic_tour(seed=seed, n_shows=n_shows, period=period, noise=noise)
            for name, make in factories.items():
                s = per_show_overlaps(shows, make, min_history)
                scores[name].append(sum(s) / len(s))
        ref = scores[reference]
        out[noise] = {"reference_mean": sum(ref) / len(ref), "models": compare_across_tours(scores, reference)}
    return out


def shift_sweep(factories: dict, shift_points, seeds, reference: str, n_shows: int = 36, min_history: int = 5) -> dict[int, dict]:
    """Backtest models on abrupt-overhaul tours (see synth.generate_shift_tour) with the shift at several shows.

    Returns {shift_at: {"reference_mean": ..., "models": compare_across_tours(...)}}.
    """
    from .synth import generate_shift_tour

    out = {}
    for shift_at in shift_points:
        scores: dict[str, list[float]] = {name: [] for name in factories}
        for seed in seeds:
            shows = generate_shift_tour(seed=seed, n_shows=n_shows, shift_at=shift_at)
            for name, make in factories.items():
                s = per_show_overlaps(shows, make, min_history)
                scores[name].append(sum(s) / len(s))
        ref = scores[reference]
        out[shift_at] = {"reference_mean": sum(ref) / len(ref), "models": compare_across_tours(scores, reference)}
    return out
