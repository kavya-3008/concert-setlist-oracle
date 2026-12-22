import pytest

from oracle.learning_curve import learning_curve
from oracle.model import SetlistModel
from oracle.naive import LastShowModel
from oracle.recency import RecencyModel

F = {"Frequency": SetlistModel, "Recency": RecencyModel, "Last": LastShowModel}


def test_shape_and_range():
    out = learning_curve(F, range(3), [(2, 4), (5, 9), (10, 35)])
    assert set(out) == set(F)
    for v in out.values():
        assert len(v) == 3 and all(0 <= x <= 1 for x in v)


def test_deterministic():
    a = learning_curve(F, range(3), [(2, 9)])
    assert a == learning_curve(F, range(3), [(2, 9)])


def test_empty_bucket_and_bad_min_history_rejected():
    with pytest.raises(ValueError):
        learning_curve(F, range(2), [(100, 200)])
    with pytest.raises(ValueError):
        learning_curve(F, range(2), [(2, 4)], min_history=0)


def test_bucket_matches_manual_average():
    out = learning_curve({"R": RecencyModel}, [5], [(10, 10)])["R"][0]
    from oracle.synth import generate_tour
    shows = generate_tour(seed=5, n_shows=36)
    m = RecencyModel().fit(shows[:10])
    exp = len(set(shows[10].songs) & set(m.predict(length=len(shows[10].songs)))) / len(shows[10].songs)
    assert out == pytest.approx(exp)
