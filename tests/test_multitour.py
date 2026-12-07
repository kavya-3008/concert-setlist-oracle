import json
from pathlib import Path

import pytest

from oracle.data import load_shows
from oracle.model import SetlistModel
from oracle.multitour import compare_across_tours, tour_scores
from oracle.recency import RecencyModel
from oracle.synth import generate_tour

ROOT = Path(__file__).resolve().parent.parent


def test_seed_11_reproduces_sample_file():
    assert generate_tour(seed=11) == load_shows(ROOT / "data/sample_tour.json")


def test_seeds_differ_and_are_deterministic():
    assert generate_tour(seed=1) == generate_tour(seed=1)
    assert generate_tour(seed=1) != generate_tour(seed=2)


def test_length_and_bad_args():
    assert len(generate_tour(seed=3, n_shows=20)) == 20
    with pytest.raises(ValueError):
        generate_tour(n_shows=1)


def test_no_drift_means_no_phase_in():
    # with drift=0 late songs keep a flat 15% rate instead of ramping to 85%
    last = generate_tour(seed=5, n_shows=200, drift=0.0)[-50:]
    rate = sum("Velvet Alarm" in s.songs for s in last) / len(last)
    assert rate < 0.4


def test_scores_are_paired_per_tour():
    sc = tour_scores({"f": SetlistModel, "r": RecencyModel}, seeds=[1, 2, 3], n_shows=20)
    assert len(sc["f"]) == len(sc["r"]) == 3
    assert all(0 <= x <= 1 for x in sc["f"] + sc["r"])


def test_compare_detects_clear_gap_and_ties():
    scores = {"ref": [0.5, 0.5, 0.5, 0.5], "better": [0.6, 0.62, 0.58, 0.61], "same": [0.5, 0.5, 0.5, 0.5]}
    r = compare_across_tours(scores, "ref", n_boot=500)
    assert r["better"]["significant"] and r["better"]["win_rate"] == 1.0
    assert r["same"]["diff"] == 0 and not r["same"]["significant"]
    with pytest.raises(KeyError):
        compare_across_tours(scores, "nope")


def test_sizing_scores_paired_and_bounded():
    from oracle.decision import expected_f1_size
    from oracle.length import decayed_length
    from oracle.multitour import sizing_scores

    fns = {"ef1": lambda h, m: expected_f1_size(m.prob), "len": lambda h, m: round(decayed_length(h))}
    sc = sizing_scores(fns, seeds=[1, 2, 3], n_shows=20)
    assert len(sc["ef1"]) == len(sc["len"]) == 3
    assert all(0 <= x <= 1 for x in sc["ef1"] + sc["len"])
    cmp = compare_across_tours(sc, "len", n_boot=200)
    assert cmp["ef1"]["n_tours"] == 3


def test_sizing_scores_deterministic():
    from oracle.multitour import sizing_scores

    fn = {"k5": lambda h, m: 5}
    assert sizing_scores(fn, [4], n_shows=15) == sizing_scores(fn, [4], n_shows=15)


def test_surprise_lifts_shape_and_reference():
    from oracle.multitour import surprise_lifts
    from oracle.surprise import RANKERS

    sc = surprise_lifts(RANKERS, seeds=[1, 2, 3], n_shows=20)
    assert len(sc) == len(RANKERS) + 1
    assert sc["Random pick"] == [0.0, 0.0, 0.0]
    assert all(len(v) == 3 and all(-1 <= x <= 1 for x in v) for v in sc.values())
    cmp = compare_across_tours(sc, "Random pick", n_boot=200)
    assert set(cmp) == set(RANKERS)


def test_surprise_lifts_deterministic():
    from oracle.multitour import surprise_lifts
    from oracle.surprise import gap_ranking

    r = {"gap": gap_ranking}
    assert surprise_lifts(r, [5], n_shows=15) == surprise_lifts(r, [5], n_shows=15)


def test_calibrated_sizing_scores_shape_and_pairing():
    from oracle.calibrated_size import calibrated_vs_raw_f1
    from oracle.multitour import calibrated_sizing_scores

    out = calibrated_sizing_scores([5, 6], n_shows=20)
    assert set(out) == {"Raw", "Recalibrated", "Raw bias", "Recalibrated bias"}
    assert all(len(v) == 2 for v in out.values())
    r = calibrated_vs_raw_f1(generate_tour(seed=5, n_shows=20))
    assert out["Raw"][0] == pytest.approx(sum(r["raw_f1"]) / r["n"])
    assert all(0 <= x <= 1 for x in out["Raw"] + out["Recalibrated"])
    cmp = compare_across_tours({"Raw": out["Raw"], "Recalibrated": out["Recalibrated"]}, "Raw")
    assert cmp["Recalibrated"]["n_tours"] == 2
