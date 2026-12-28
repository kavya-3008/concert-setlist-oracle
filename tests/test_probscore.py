import math

import pytest

from oracle.multitour import compare_across_tours
from oracle.probscore import log_loss, probability_scores, tour_losses
from oracle.recency import RecencyModel
from oracle.synth import generate_tour


def test_log_loss_known_values():
    assert log_loss([(0.5, 1), (0.5, 0)]) == pytest.approx(math.log(2))
    assert log_loss([(1.0, 1)]) < 0.01  # clipped, not zero, but tiny


def test_log_loss_clips_certain_wrong_prediction():
    v = log_loss([(0.0, 1)])
    assert math.isfinite(v) and v == pytest.approx(-math.log(1e-3))


def test_log_loss_empty_rejected():
    with pytest.raises(ValueError):
        log_loss([])


def test_tour_losses_sane_and_better_than_coin_flip():
    r = tour_losses(generate_tour(seed=1), RecencyModel)
    assert 0 < r["brier"] < 0.25 and 0 < r["log_loss"] < math.log(2)


def test_scores_paired_and_comparable():
    f = {"Recency": RecencyModel, "Frequency": lambda: RecencyModel(decay=1.0)}
    s = probability_scores(f, range(3), "brier")
    assert len(s["Recency"]) == len(s["Frequency"]) == 3
    assert "Frequency" in compare_across_tours(s, "Recency")


def test_bad_metric_rejected():
    with pytest.raises(ValueError):
        probability_scores({"R": RecencyModel}, range(1), "mse")
