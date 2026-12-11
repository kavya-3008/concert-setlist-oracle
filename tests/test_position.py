from oracle.data import Show
from oracle.position import DecayedPositionModel
from oracle.recency import RecencyModel


def shows_with_move(n=20):
    out = []
    for i in range(n):
        # "Mover" opens for the first half, then closes. "Anchor" stays in the middle.
        songs = ["Mover", "Anchor", "Other"] if i < n // 2 else ["Other", "Anchor", "Mover"]
        out.append(Show(f"2026-01-{i + 1:02d}", "X", tuple(songs)))
    return out


def test_same_songs_as_recency():
    shows = shows_with_move()
    a = set(RecencyModel().fit(shows).predict(2))
    b = set(DecayedPositionModel().fit(shows).predict(2))
    assert a == b


def test_follows_drifting_position():
    shows = shows_with_move()
    assert DecayedPositionModel(0.7).fit(shows).predict(3) == ["Other", "Anchor", "Mover"]


def test_decay_one_matches_plain_mean_order():
    shows = shows_with_move()
    m = DecayedPositionModel(1.0).fit(shows)
    for s, st in m.stats.items():
        assert abs(m.decayed_pos[s] - st.mean_pos) < 1e-12


def test_positions_in_unit_interval():
    m = DecayedPositionModel().fit(shows_with_move())
    assert all(0 <= p <= 1 for p in m.decayed_pos.values())
