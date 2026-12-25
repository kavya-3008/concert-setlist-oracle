import pytest

from oracle.calendar_decay import CalendarRecencyModel, generate_gapped_tour
from oracle.data import Show
from oracle.recency import RecencyModel


def test_equal_gaps_match_show_decay():
    shows = [Show(f"2026-01-{i + 1:02d}", "A", ("x", "y") if i % 2 else ("x", "z")) for i in range(10)]
    # one day per show: half-life h equals decay 0.5 ** (1 / h)
    h = 3.0
    cal = CalendarRecencyModel(h).fit(shows).prob
    rec = RecencyModel(decay=0.5 ** (1 / h)).fit(shows).prob
    assert cal == pytest.approx(rec)


def test_long_break_discounts_old_shows():
    shows = [Show("2026-01-01", "A", ("old", "x")), Show("2026-03-01", "A", ("new", "x"))]
    p = CalendarRecencyModel(4.0).fit(shows).prob
    assert p["new"] > 0.99 and p["old"] < 0.01


def test_bad_half_life():
    with pytest.raises(ValueError):
        CalendarRecencyModel(0)


def test_gapped_tour_has_irregular_sorted_dates_and_is_deterministic():
    a = generate_gapped_tour(seed=3)
    assert a == generate_gapped_tour(seed=3)
    dates = [s.date for s in a]
    assert dates == sorted(set(dates))
    from datetime import date
    gaps = {(date.fromisoformat(y) - date.fromisoformat(x)).days for x, y in zip(dates, dates[1:])}
    assert 1 in gaps and max(gaps) > 1


def test_gapped_tour_validation():
    with pytest.raises(ValueError):
        generate_gapped_tour(drift_clock="week")
    with pytest.raises(ValueError):
        generate_gapped_tour(n_shows=1)


def test_gapped_scores_are_paired_per_tour():
    from oracle.calendar_decay import gapped_scores

    s = gapped_scores({"rec": RecencyModel, "cal": lambda: CalendarRecencyModel(4)}, range(3), "day")
    assert len(s["rec"]) == len(s["cal"]) == 3 and all(0 <= x <= 1 for x in s["cal"])
