import pytest

from oracle.data import Show
from oracle.debut import DebutRecencyModel
from oracle.recency import RecencyModel
from oracle.synth import generate_tour


def _shows(rows):
    return [Show(f"2026-01-{i + 1:02d}", "X", tuple(r)) for i, r in enumerate(rows)]


def test_new_song_scored_higher_than_plain_recency():
    shows = _shows([["A", "B"]] * 8 + [["A", "N"], ["A", "N"]])
    assert DebutRecencyModel(0.85, prior=0.5).fit(shows).probability("N") > RecencyModel(0.85).fit(shows).probability("N")


def test_song_present_from_start_matches_recency_with_zero_prior():
    shows = _shows([["A", "B"], ["A"], ["A", "B"], ["A"]])
    assert DebutRecencyModel(0.85, prior=0).fit(shows).probability("A") == pytest.approx(RecencyModel(0.85).fit(shows).probability("A"))


def test_prior_stops_single_play_reaching_one():
    shows = _shows([["A"], ["A"], ["A", "N"]])
    assert DebutRecencyModel(0.85, prior=0).fit(shows).probability("N") == pytest.approx(1.0)
    assert DebutRecencyModel(0.85, prior=2).fit(shows).probability("N") < 0.5


def test_probabilities_valid_and_predict_length():
    m = DebutRecencyModel().fit(generate_tour(seed=3, n_shows=20))
    assert all(0.0 <= p <= 1.0 for p in m.prob.values())
    assert len(m.predict(length=6)) == 6


def test_negative_prior_rejected():
    with pytest.raises(ValueError):
        DebutRecencyModel(prior=-1)
