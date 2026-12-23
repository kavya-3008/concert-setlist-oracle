import pytest

from oracle.changepoint import ChangePointModel, find_segment_start
from oracle.multitour import shift_sweep
from oracle.recency import RecencyModel
from oracle.synth import ROTATING, generate_shift_tour, generate_tour


def test_shift_tour_has_two_pools():
    shows = generate_shift_tour(seed=3, shift_at=10, overlap=2)
    pre = {s for sh in shows[:10] for s in sh.songs[1:-1]}
    post = {s for sh in shows[10:] for s in sh.songs[1:-1]}
    assert len(pre & post) <= 2 and post - pre
    assert all(s in ROTATING for s in pre | post)
    assert generate_shift_tour(seed=3, shift_at=10) == generate_shift_tour(seed=3, shift_at=10)


@pytest.mark.parametrize("kw", [dict(shift_at=0), dict(shift_at=36), dict(n_play=9), dict(overlap=9), dict(n_shows=1)])
def test_shift_tour_validation(kw):
    with pytest.raises(ValueError):
        generate_shift_tour(**kw)


def test_detects_the_overhaul():
    shows = generate_shift_tour(seed=5, shift_at=15, overlap=0, pool_size=7)
    start = find_segment_start(shows[:24], 0.6, 2, 0.85, 3)
    assert 15 <= start <= 17


def test_no_restart_on_stationary_tour():
    shows = generate_tour(seed=2, drift=0.0)
    assert find_segment_start(shows, 0.6, 2, 0.85, 3) == 0


def test_matches_recency_when_no_change():
    shows = generate_tour(seed=2, drift=0.0)
    cp = ChangePointModel().fit(shows)
    assert cp.segment_start == 0
    assert cp.prob == RecencyModel().fit(shows).prob


def test_beats_recency_after_shift():
    shows = generate_shift_tour(seed=5, shift_at=15, overlap=0, pool_size=7)[:22]
    cp = ChangePointModel().fit(shows)
    assert cp.segment_start > 0
    post = set(shows[-1].songs)
    assert len(set(cp.predict(8)) & post) >= len(set(RecencyModel().fit(shows).predict(8)) & post)


@pytest.mark.parametrize("kw", [dict(threshold=1.5), dict(patience=0), dict(min_segment=0)])
def test_validation(kw):
    with pytest.raises(ValueError):
        ChangePointModel(**kw)


def test_shift_sweep_shape():
    out = shift_sweep({"R": RecencyModel, "C": ChangePointModel}, [12, 20], range(4), "R")
    assert set(out) == {12, 20} and "C" in out[12]["models"]
