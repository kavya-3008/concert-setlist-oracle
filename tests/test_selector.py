from oracle.carryover import CarryoverModel
from oracle.recency import RecencyModel
from oracle.selector import SelectedModel, inner_overlap
from oracle.synth import generate_rotating_tour, generate_tour


def test_picks_carryover_when_songs_are_rested():
    shows = generate_rotating_tour(seed=3, n_shows=36, rest=1.0)
    m = SelectedModel().fit(shows)
    assert m.choice == "carry-over"
    assert m.prob == CarryoverModel().fit(shows).prob


def test_picks_recency_on_drift_tour():
    shows = generate_tour(seed=5, n_shows=36)
    m = SelectedModel().fit(shows)
    assert m.choice == "recency"
    assert m.prob == RecencyModel().fit(shows).prob


def test_short_history_defaults_to_first_candidate():
    shows = generate_rotating_tour(seed=1, n_shows=6, rest=1.0)
    assert SelectedModel().fit(shows).choice == "recency"


def test_margin_blocks_marginal_switch():
    shows = generate_rotating_tour(seed=3, n_shows=36, rest=1.0)
    assert SelectedModel(margin=1.0).fit(shows).choice == "recency"


def test_inner_overlap_uses_only_given_shows_and_is_a_fraction():
    shows = generate_tour(seed=2, n_shows=12)
    v = inner_overlap(shows, RecencyModel)
    assert 0 < v <= 1
    assert predicted_ok(SelectedModel().fit(shows), shows)


def predicted_ok(model, shows):
    return len(model.predict(length=len(shows[-1].songs))) == len(shows[-1].songs)
