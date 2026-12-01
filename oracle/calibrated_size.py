"""Expected-F1 set-size selection on isotonic-recalibrated probabilities.

Expected-F1 sizing (decision.py) trusts the recency probabilities, and the calibration section shows
they are miscalibrated (rare songs underconfident, staples overconfident). Here each held-out show
is sized from probabilities recalibrated on earlier held-out folds only, so nothing leaks.
"""
from __future__ import annotations

from .calibration import IsotonicCalibrator
from .data import Show
from .decision import expected_f1_size
from .length import f1
from .recency import RecencyModel


def calibrated_vs_raw_f1(shows: list[Show], min_history: int = 5, warmup: int = 3, decay: float = 0.85) -> dict:
    """Per-fold F1 of expected-F1 sizing on raw vs recalibrated probabilities (same folds).

    Folds before `warmup` earlier folds exist are skipped. Ranking uses the probability being sized,
    with the raw probability as tie-break (isotonic output has flat stretches).
    """
    folds = []
    for i in range(min_history, len(shows)):
        model = RecencyModel(decay).fit(shows[:i])
        actual = set(shows[i].songs)
        folds.append((model.prob, actual))
    if len(folds) <= warmup:
        raise ValueError("not enough shows to backtest")
    raw_f1, cal_f1, raw_size, cal_size, true_size = [], [], [], [], []
    for k in range(warmup, len(folds)):
        pairs = [(p, 1.0 if s in actual else 0.0) for prob, actual in folds[:k] for s, p in prob.items()]
        cal = IsotonicCalibrator().fit(pairs)
        prob, actual = folds[k]
        cprob = {s: cal.transform(p) for s, p in prob.items()}
        n_raw = max(1, expected_f1_size(prob))
        n_cal = max(1, expected_f1_size(cprob))
        top_raw = sorted(prob, key=lambda s: (-prob[s], s))[:n_raw]
        top_cal = sorted(prob, key=lambda s: (-cprob[s], -prob[s], s))[:n_cal]
        raw_f1.append(f1(actual, set(top_raw))[2])
        cal_f1.append(f1(actual, set(top_cal))[2])
        raw_size.append(n_raw - len(actual))
        cal_size.append(n_cal - len(actual))
    n = len(raw_f1)
    return {"raw_f1": raw_f1, "cal_f1": cal_f1, "n": n,
            "raw_bias": sum(raw_size) / n, "cal_bias": sum(cal_size) / n}
