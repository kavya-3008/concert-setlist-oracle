import pytest

from oracle.recency import RecencyModel
from oracle.shortlist import conformal_threshold, fold_scores, shortlist_across_tours, shortlist_backtest
from oracle.synth import generate_tour


def test_threshold_covers_target_fraction():
    scores = [i / 100 for i in range(1, 100)]
    t = conformal_threshold(scores, 0.9)
    frac = sum(s >= t for s in scores) / len(scores)
    assert 0.9 <= frac < 0.95


def test_threshold_empty_and_small_samples_keep_everything():
    assert conformal_threshold([], 0.9) == 0.0
    assert conformal_threshold([0.3, 0.6], 0.95) == 0.0


def test_threshold_monotone_in_target():
    scores = [0.1, 0.2, 0.2, 0.4, 0.5, 0.7, 0.8, 0.9, 0.9, 1.0] * 3
    assert conformal_threshold(scores, 0.95) <= conformal_threshold(scores, 0.8)


def test_threshold_rejects_bad_target():
    for bad in (0, 1, -0.1, 1.5):
        with pytest.raises(ValueError):
            conformal_threshold([0.5], bad)


def test_fold_scores_played_are_known_songs():
    folds = fold_scores(generate_tour(seed=1, n_shows=12), RecencyModel, min_history=5)
    assert len(folds) == 7
    for probs, played in folds:
        assert played <= set(probs)


def test_no_lookahead_dropping_last_fold_only_removes_it():
    folds = fold_scores(generate_tour(seed=3, n_shows=30), RecencyModel)
    assert shortlist_backtest(folds[:-1], 0.9)["n"] == shortlist_backtest(folds, 0.9)["n"] - 1


def test_higher_target_gives_longer_shortlist_and_more_recall():
    folds = fold_scores(generate_tour(seed=5, n_shows=36), RecencyModel)
    lo, hi = shortlist_backtest(folds, 0.7), shortlist_backtest(folds, 0.95)
    assert hi["size"] >= lo["size"] and hi["recall"] >= lo["recall"]


def test_too_few_shows_raises():
    with pytest.raises(ValueError):
        shortlist_backtest(fold_scores(generate_tour(seed=1, n_shows=6), RecencyModel), 0.9)


def test_across_tours_shapes_and_recall_near_target():
    r = shortlist_across_tours(RecencyModel, [0.9], range(10, 14))
    assert len(r[0.9]["recall"]) == 4
    assert all(0.75 < x <= 1 for x in r[0.9]["recall"])
