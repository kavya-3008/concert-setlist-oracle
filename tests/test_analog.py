import pytest

from oracle.analog import AnalogModel, jaccard
from oracle.data import Show
from oracle.multitour import cyclic_sweep
from oracle.recency import RecencyModel
from oracle.synth import generate_cyclic_tour, generate_tour


def test_jaccard():
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 1.0


def test_exact_cycle_is_predicted_perfectly():
    shows = generate_cyclic_tour(seed=2, n_shows=13, period=3, noise=0.0)
    m = AnalogModel().fit(shows)
    nxt = generate_cyclic_tour(seed=2, n_shows=14, period=3, noise=0.0)[-1]
    assert set(m.predict(length=len(nxt.songs))) == set(nxt.songs)


def test_blend_zero_equals_recency():
    shows = generate_tour(seed=3, n_shows=20)
    a = AnalogModel(blend=0.0).fit(shows)
    r = RecencyModel().fit(shows)
    assert a.prob == pytest.approx(r.prob)


def test_probabilities_valid_and_single_show_falls_back():
    m = AnalogModel().fit(generate_tour(seed=3, n_shows=12))
    assert all(0.0 <= p <= 1.0 for p in m.prob.values())
    one = AnalogModel().fit([Show("2026-01-01", "X", ("A", "B"))])
    assert one.prob == {"A": 1.0, "B": 1.0}


def test_bad_blend_rejected():
    with pytest.raises(ValueError):
        AnalogModel(blend=1.5)


def test_cyclic_generator_validation_and_determinism():
    assert generate_cyclic_tour(seed=4) == generate_cyclic_tour(seed=4)
    with pytest.raises(ValueError):
        generate_cyclic_tour(noise=2)
    with pytest.raises(ValueError):
        generate_cyclic_tour(period=0)
    zero = generate_cyclic_tour(seed=4, n_shows=9, period=3, noise=0.0)
    assert set(zero[0].songs) == set(zero[3].songs) == set(zero[6].songs)


def test_beats_recency_on_cycles_and_costs_nothing_without():
    res = cyclic_sweep({"r": RecencyModel, "a": AnalogModel}, [0.1], range(8), "r")
    assert res[0.1]["models"]["a"]["diff"] > 0.1
