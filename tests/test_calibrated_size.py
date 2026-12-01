import pytest

from oracle.calibrated_size import calibrated_vs_raw_f1
from oracle.data import Show


def _tour(n=12):
    songs = ("A", "B", "C", "D")
    return [Show(f"2026-01-{i + 1:02d}", "X", songs) for i in range(n)]


def test_constant_tour_is_perfect_both_ways():
    res = calibrated_vs_raw_f1(_tour())
    assert all(x == pytest.approx(1.0) for x in res["raw_f1"] + res["cal_f1"])
    assert res["cal_bias"] == 0


def test_fold_count_and_alignment():
    res = calibrated_vs_raw_f1(_tour(12), min_history=5, warmup=3)
    assert res["n"] == len(res["raw_f1"]) == len(res["cal_f1"]) == 12 - 5 - 3


def test_needs_enough_shows():
    with pytest.raises(ValueError):
        calibrated_vs_raw_f1(_tour(8))


def test_calibration_uses_only_past_folds():
    # Changing the last show must not change earlier folds' scores.
    a = _tour(12)
    b = a[:-1] + [Show("2026-01-12", "X", ("A", "Z"))]
    ra, rb = calibrated_vs_raw_f1(a), calibrated_vs_raw_f1(b)
    assert ra["cal_f1"][:-1] == rb["cal_f1"][:-1]
