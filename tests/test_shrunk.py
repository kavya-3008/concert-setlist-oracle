import pytest

from oracle.data import Show
from oracle.recency import RecencyModel
from oracle.shrunk import ShrunkRecencyModel
from oracle.synth import generate_tour


def test_zero_strength_equals_recency():
    shows = generate_tour(seed=2)
    assert ShrunkRecencyModel(strength=0).fit(shows).prob == pytest.approx(RecencyModel().fit(shows).prob)


def test_debut_is_pulled_down_and_staple_stays_high():
    shows = [Show(f"2026-01-{i + 1:02d}", "A", ("staple", "x", "y")) for i in range(6)]
    shows.append(Show("2026-01-07", "A", ("staple", "debut", "y")))
    raw = RecencyModel().fit(shows).prob
    shr = ShrunkRecencyModel(strength=3).fit(shows).prob
    assert shr["debut"] != raw["debut"]
    assert shr["staple"] > 0.9 and shr["staple"] <= raw["staple"] + 1e-9
    assert all(0 <= p <= 1 for p in shr.values())


def test_prediction_shape():
    shows = generate_tour(seed=3)
    pred = ShrunkRecencyModel().fit(shows).predict(length=8)
    assert len(pred) == 8 and len(set(pred)) == 8


def test_negative_strength_rejected():
    with pytest.raises(ValueError):
        ShrunkRecencyModel(strength=-1)
