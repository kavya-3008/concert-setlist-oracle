import importlib.util
from pathlib import Path

import pytest

from oracle.data import Show
from oracle.naive import LastShowModel
from oracle.real import CREDIT, REAL_MODELS, load_real, real_backtest, typical_show

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "data/real/the_1975.json"


def test_saved_tour_is_real_and_credited():
    d = load_real(REAL)
    assert len(d["shows"]) >= 20
    assert "setlist.fm" in d["source"] and CREDIT == "Setlist data from setlist.fm"
    assert d["date_fetched"] and d["artist"] == "the_1975"
    dates = [s.date for s in d["shows"]]
    assert dates == sorted(dates)
    assert all(len(s.songs) >= 20 for s in d["shows"])


def test_no_secret_in_saved_data():
    import os
    key = os.environ.get("SETLISTFM_API_KEY")
    if key:
        assert key not in REAL.read_text()


def test_real_backtest_uses_only_earlier_shows_and_is_reproducible():
    shows = load_real(REAL)["shows"]
    rows = real_backtest(shows)
    assert [r["model"] for r in rows] == list(REAL_MODELS)
    assert all(0 < r["overlap"] <= 1 for r in rows)
    assert rows[0]["shows_scored"] == len(shows) - 5
    assert real_backtest(shows) == rows
    by = {r["model"]: r["overlap"] for r in rows}
    # the real-data result reported in the README: repeating the last show beats whole-tour frequency
    assert by["Repeat the last show"] > by["Most played over the whole tour so far"]


def test_typical_show_marks_hits_and_misses():
    shows = [Show(f"2026-01-{i + 1:02d}", "X", ("A", "B", "C") if i % 2 else ("A", "B", "D")) for i in range(10)]
    t = typical_show(shows, LastShowModel)
    assert len(t["predicted"]) == len(t["actual"]) == 3
    assert sum(h for _, h in t["predicted"]) == sum(h for _, h in t["actual"])
    assert t["overlap"] == pytest.approx(2 / 3) or t["overlap"] == pytest.approx(1.0)


def test_clean_filters_tour_short_sets_tape_and_dupes():
    spec = importlib.util.spec_from_file_location("fetch_real", ROOT / "scripts/fetch_real.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def sl(date, tour, names, city="X"):
        return {"eventDate": date, "tour": {"name": tour}, "venue": {"city": {"name": city}},
                "sets": {"set": [{"song": [{"name": n} for n in names] + [{"name": "Intro", "tape": True}]}]}}

    songs = [f"S{i}" for i in range(20)]
    raw = [sl("02-01-2024", "T", songs), sl("01-01-2024", "T", songs), sl("01-01-2024", "T", songs),
           sl("03-01-2024", "T", songs[:5]), sl("04-01-2024", "Other", songs)]
    out = mod.clean(raw, "T")
    assert [s["date"] for s in out] == ["2024-01-01", "2024-01-02"]
    assert "Intro" not in out[0]["songs"] and len(out[0]["songs"]) == 20


def test_second_artist_saved_and_credited():
    d = load_real(ROOT / "data/real/harry_styles.json")
    assert d["artist"] == "harry_styles" and "setlist.fm" in d["source"] and d["date_fetched"]
    assert len(d["shows"]) >= 100
    dates = [s.date for s in d["shows"]]
    assert dates == sorted(dates) and len(set((s.date, s.city) for s in d["shows"])) == len(dates)
    assert all(len(s.songs) >= 16 for s in d["shows"])


def test_second_artist_backtest_reproducible_subset():
    from oracle.naive import LastShowModel
    from oracle.recency import RecencyModel
    shows = load_real(ROOT / "data/real/harry_styles.json")["shows"][:40]
    rows = real_backtest(shows, {"last": LastShowModel, "recency": RecencyModel})
    assert rows[0]["shows_scored"] == 35 and all(0.5 < r["overlap"] <= 1 for r in rows)


def test_saved_sabrina_carpenter_tour_is_real_and_backtests():
    d = load_real(ROOT / "data/real/sabrina_carpenter.json")
    assert d["artist"] == "sabrina_carpenter" and "setlist.fm" in d["source"] and d["date_fetched"]
    assert len(d["shows"]) >= 20 and all(len(s.songs) >= 19 for s in d["shows"])
    by = {r["model"]: r["overlap"] for r in real_backtest(d["shows"])}
    assert by["Repeat the last show"] > by["Most played over the whole tour so far"]
