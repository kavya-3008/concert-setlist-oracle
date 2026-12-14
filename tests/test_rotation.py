import pytest

from oracle.carryover import CarryoverModel
from oracle.model import SetlistModel
from oracle.multitour import rotation_sweep
from oracle.recency import RecencyModel
from oracle.synth import ROTATING, generate_rotating_tour


def test_deterministic_and_shape():
    a = generate_rotating_tour(seed=4, n_shows=12)
    assert a == generate_rotating_tour(seed=4, n_shows=12)
    assert len(a) == 12 and all(len(s.songs) == 8 for s in a)
    assert all(s.songs[0] == "Open Windows" and s.songs[-1] == "Everyone Sings" for s in a)
    assert len({x for s in a for x in s.songs[1:-1]} - set(ROTATING)) == 0


def test_full_rest_never_repeats_back_to_back():
    shows = generate_rotating_tour(seed=2, n_shows=30, rest=1.0, n_play=6)
    for prev, cur in zip(shows, shows[1:]):
        assert not set(prev.songs[1:-1]) & set(cur.songs[1:-1])


def test_no_rest_repeats_happen():
    shows = generate_rotating_tour(seed=2, n_shows=30, rest=0.0)
    assert any(set(p.songs[1:-1]) & set(c.songs[1:-1]) for p, c in zip(shows, shows[1:]))


@pytest.mark.parametrize("kw", [{"rest": 1.5}, {"n_shows": 1}, {"n_play": 0}, {"n_play": 99}])
def test_bad_args(kw):
    with pytest.raises(ValueError):
        generate_rotating_tour(**kw)


def test_carryover_beats_recency_under_strong_rest():
    res = rotation_sweep({"r": RecencyModel, "c": CarryoverModel, "f": SetlistModel}, [0.8], range(5), "r")
    m = res[0.8]["models"]
    assert m["c"]["diff"] > 0.05 and m["c"]["significant"]
    assert m["f"]["diff"] > 0  # recency chases last night's songs, which are rested
