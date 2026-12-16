import pytest

from oracle.data import Show
from oracle.multitour import rotation_sweep
from oracle.pooled import PooledCarryoverModel
from oracle.recency import RecencyModel
from oracle.synth import generate_rotating_tour, generate_tour


def test_factors_near_one_without_memory():
    m = PooledCarryoverModel().fit(generate_rotating_tour(seed=1, n_shows=36, rest=0.0))
    assert 0.8 < m.f_in < 1.2 and 0.8 < m.f_out < 1.2


def test_rest_gives_factor_below_one_for_repeats():
    m = PooledCarryoverModel().fit(generate_rotating_tour(seed=1, n_shows=36, rest=1.0))
    assert m.f_in < m.f_out and m.f_in < 0.5


def test_probabilities_valid_and_predict_length():
    m = PooledCarryoverModel().fit(generate_tour(seed=3, n_shows=20))
    assert all(0.0 <= p <= 1.0 for p in m.prob.values())
    assert len(m.predict(length=5)) == 5


def test_constant_setlist_degenerates_cleanly():
    shows = [Show(f"2026-01-0{i}", "X", ("A", "B")) for i in range(1, 6)]
    m = PooledCarryoverModel().fit(shows)
    assert (m.f_in, m.f_out) == (1.0, 1.0)
    assert set(m.predict(length=2)) == {"A", "B"}


def test_beats_recency_under_strong_rest():
    res = rotation_sweep({"r": RecencyModel, "p": PooledCarryoverModel}, [0.8], range(5), "r")
    assert res[0.8]["models"]["p"]["diff"] > 0.05
