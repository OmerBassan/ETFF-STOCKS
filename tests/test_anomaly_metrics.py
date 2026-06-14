"""
Correctness tests for phase6.anomaly_metrics on synthetic panels with known answers.

A perfect predictor (pred == realized) must score the ceiling on every metric; an
inverted predictor must floor it; a random predictor must sit at the no-skill baseline.
These pin down the alignment and the metric maths independent of any checkpoint.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from phase6.anomaly_metrics import (  # noqa: E402
    forward_cumulative,
    precision_at_k,
    regime_conditioned_rank_ic,
    tail_detection_auc,
)


def _panel(n_days=120, n_assets=20, seed=0):
    """Random wide (Date × Ticker) panel of daily deviations."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    cols = [f"A{i:02d}" for i in range(n_assets)]
    return pd.DataFrame(rng.standard_normal((n_days, n_assets)), index=dates, columns=cols)


def test_forward_cumulative_matches_manual_sum():
    # Ramp so the forward sum is exactly computable: x[t,i] = t (same across assets).
    dates = pd.bdate_range("2024-01-01", periods=10)
    x = pd.DataFrame(np.arange(10).reshape(-1, 1) * np.ones((1, 3)),
                     index=dates, columns=["A", "B", "C"])
    H = 3
    fc = forward_cumulative(x, H)
    # At t=0: sum of rows 1,2,3 = 1+2+3 = 6
    assert fc.iloc[0, 0] == pytest.approx(6.0)
    # At t=4: rows 5,6,7 = 18
    assert fc.iloc[4, 0] == pytest.approx(18.0)
    # Exactly the trailing H rows lack a full forward window → NaN; all earlier rows valid.
    assert fc.iloc[:-H].notna().all().all()
    assert fc.iloc[-H:].isna().all().all()


def test_precision_at_k_perfect_inverted_random():
    realized = _panel(seed=1)
    perfect = realized.copy()
    inverted = -realized
    rng = np.random.default_rng(99)
    random = pd.DataFrame(rng.standard_normal(realized.shape),
                          index=realized.index, columns=realized.columns)

    k = 4
    pk_perfect = precision_at_k(perfect, realized, k=k, exclude=())
    pk_inverted = precision_at_k(inverted, realized, k=k, exclude=())
    pk_random = precision_at_k(random, realized, k=k, exclude=())

    assert pk_perfect.top_overlap == pytest.approx(1.0)
    assert pk_perfect.bottom_overlap == pytest.approx(1.0)
    # Inverted: predicted top-K are realized bottom-K → ~zero overlap with realized top.
    assert pk_inverted.top_overlap < 0.1
    # Random sits near the K/N baseline (loose band).
    assert abs(pk_random.top_overlap - pk_random.random_overlap) < 0.12


def test_regime_rank_ic_perfect_and_random():
    realized = _panel(seed=2)
    perfect = realized.copy()
    rng = np.random.default_rng(7)
    random = pd.DataFrame(rng.standard_normal(realized.shape),
                          index=realized.index, columns=realized.columns)

    reg_perfect = regime_conditioned_rank_ic(perfect, realized, exclude=())
    reg_random = regime_conditioned_rank_ic(random, realized, exclude=())

    assert reg_perfect["overall"].summary.mean_ic == pytest.approx(1.0, abs=1e-9)
    for b in ("low_disp", "mid_disp", "high_disp"):
        assert reg_perfect[b].summary.mean_ic == pytest.approx(1.0, abs=1e-9)
    # Random IC ≈ 0 with a small |t|.
    assert abs(reg_random["overall"].summary.mean_ic) < 0.1
    assert abs(reg_random["overall"].summary.t_stat) < 3.0


def test_tail_auc_perfect_inverted_random():
    realized = _panel(seed=3)
    perfect = realized.copy()
    inverted = -realized
    rng = np.random.default_rng(11)
    random = pd.DataFrame(rng.standard_normal(realized.shape),
                          index=realized.index, columns=realized.columns)

    def _by_task(aucs):
        return {a.task: a for a in aucs}

    perfect_a = _by_task(tail_detection_auc(perfect, realized, exclude=()))
    inverted_a = _by_task(tail_detection_auc(inverted, realized, exclude=()))
    random_a = _by_task(tail_detection_auc(random, realized, exclude=()))

    # Perfect signed predictor → top-tail ROC-AUC 1.0; magnitude (|pred|) also 1.0.
    assert perfect_a["positive_tail"].roc_auc == pytest.approx(1.0, abs=1e-6)
    assert perfect_a["negative_tail"].roc_auc == pytest.approx(1.0, abs=1e-6)
    assert perfect_a["magnitude"].roc_auc == pytest.approx(1.0, abs=1e-6)
    # Inverted signed predictor → directional tails flip to 0.0, but |pred| magnitude
    # is sign-blind so it still detects which nodes deviate hard → stays ~1.0.
    assert inverted_a["positive_tail"].roc_auc < 0.05
    assert inverted_a["magnitude"].roc_auc == pytest.approx(1.0, abs=1e-6)
    # Random → ROC-AUC ≈ 0.5; PR-AUC ≈ prevalence (~tail_q).
    assert abs(random_a["positive_tail"].roc_auc - 0.5) < 0.1
    assert abs(random_a["magnitude"].pr_auc - random_a["magnitude"].prevalence) < 0.1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
