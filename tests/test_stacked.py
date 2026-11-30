import pytest

from oracle.data import Show
from oracle.recency import RecencyModel
from oracle.stacked import StackedModel, fit_logistic, song_features


def tour(pattern):
    return [Show(f"2026-03-{i + 1:02d}", "X", ("Core", "Alt") if p else ("Core",)) for i, p in enumerate(pattern)]


def test_logistic_learns_separable_signal():
    X = [[0.0], [0.1], [0.9], [1.0]] * 5
    y = [0.0, 0.0, 1.0, 1.0] * 5
    w = fit_logistic(X, y, epochs=500)
    assert w[1] > 0
    assert w[0] + w[1] * 0.95 > 0 > w[0] + w[1] * 0.05


def test_logistic_validates_input():
    with pytest.raises(ValueError):
        fit_logistic([], [])
    with pytest.raises(ValueError):
        fit_logistic([[1.0]], [1.0, 0.0])


def test_features_shape_and_gap():
    shows = tour([1, 0, 0, 1, 0, 0])
    f = song_features(shows, decays=(0.5, 1.0))
    assert len(f["Alt"]) == 3
    assert f["Alt"][2] == pytest.approx(0.2)  # last played 2 shows ago
    assert f["Core"][2] == 0.0


def test_probabilities_bounded_and_predict_length():
    shows = tour([1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1])
    m = StackedModel().fit(shows)
    assert m.weights is not None
    assert all(0.0 <= m.probability(s) <= 1.0 for s in m.stats)
    assert len(m.predict(length=1)) == 1


def test_short_history_falls_back_to_recency():
    shows = tour([1, 0, 1])
    m = StackedModel(min_train=5).fit(shows)
    assert m.weights is None
    assert m.probability("Alt") == pytest.approx(RecencyModel(0.5).fit(shows).probability("Alt"))


def test_staple_ranked_above_rare_song():
    shows = tour([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    m = StackedModel().fit(shows)
    assert m.probability("Core") > m.probability("Alt")
