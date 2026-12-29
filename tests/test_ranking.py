import pytest

from oracle.multitour import compare_across_tours
from oracle.ranking import average_precision, ranking_scores, roc_auc, show_rankings
from oracle.recency import RecencyModel
from oracle.synth import generate_tour


def test_perfect_ranking():
    s = [(0.9, 1), (0.8, 1), (0.2, 0), (0.1, 0)]
    assert average_precision(s) == 1.0 and roc_auc(s) == 1.0


def test_worst_ranking():
    s = [(0.9, 0), (0.8, 0), (0.2, 1), (0.1, 1)]
    assert roc_auc(s) == 0.0
    assert average_precision(s) == pytest.approx((1 / 3 + 2 / 4) / 2)


def test_known_average_precision():
    s = [(0.9, 1), (0.8, 0), (0.7, 1), (0.1, 0)]
    assert average_precision(s) == pytest.approx((1 + 2 / 3) / 2)
    assert roc_auc(s) == pytest.approx(0.75)


def test_all_tied_scores_are_chance():
    s = [(0.5, 1), (0.5, 0), (0.5, 0), (0.5, 1)]
    assert roc_auc(s) == 0.5
    assert average_precision(s) == pytest.approx(0.5)  # base rate


def test_tie_result_independent_of_input_order():
    s = [(0.5, 1), (0.5, 0), (0.3, 1), (0.3, 0)]
    assert roc_auc(s) == roc_auc(s[::-1]) and average_precision(s) == average_precision(s[::-1])


def test_degenerate_inputs_rejected():
    with pytest.raises(ValueError):
        average_precision([(0.5, 0)])
    with pytest.raises(ValueError):
        roc_auc([(0.5, 1)])


def test_show_rankings_in_range_and_beats_chance():
    r = show_rankings(generate_tour(seed=1), RecencyModel)
    assert all(0 <= x["ap"] <= 1 and 0 <= x["auc"] <= 1 for x in r)
    assert sum(x["auc"] for x in r) / len(r) > 0.6


def test_scores_paired_and_comparable():
    f = {"Recency": RecencyModel, "Frequency": lambda: RecencyModel(decay=1.0)}
    s = ranking_scores(f, range(3), "auc")
    assert len(s["Recency"]) == len(s["Frequency"]) == 3
    assert "Frequency" in compare_across_tours(s, "Recency")


def test_bad_metric_rejected():
    with pytest.raises(ValueError):
        ranking_scores({"R": RecencyModel}, range(1), "ndcg")
