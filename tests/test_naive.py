import pytest

from oracle.data import Show
from oracle.naive import LastKModel, LastShowModel
from oracle.synth import generate_tour


def _shows():
    return [
        Show("2026-01-01", "X", ("A", "B", "C")),
        Show("2026-01-02", "X", ("A", "B", "D")),
        Show("2026-01-03", "X", ("A", "E", "D")),
    ]


def test_last_show_repeats_previous_set():
    m = LastShowModel().fit(_shows())
    assert set(m.predict(length=3)) == {"A", "E", "D"}


def test_last_k_uses_window_fractions():
    m = LastKModel(k=2).fit(_shows())
    assert m.prob["A"] == pytest.approx(1.0, abs=1e-3)
    assert m.prob["D"] == pytest.approx(1.0, abs=1e-3)
    assert m.prob["B"] == pytest.approx(0.5, abs=1e-3)
    assert m.prob["C"] < 1e-3


def test_window_larger_than_history_is_fine():
    m = LastKModel(k=50).fit(_shows())
    assert m.prob["A"] == pytest.approx(1.0, abs=1e-3)


def test_bad_k_rejected():
    with pytest.raises(ValueError):
        LastKModel(k=0)


def test_predict_length_and_determinism():
    shows = generate_tour(seed=4, n_shows=15)
    a = LastKModel().fit(shows).predict(length=8)
    b = LastKModel().fit(shows).predict(length=8)
    assert a == b and len(a) == 8
