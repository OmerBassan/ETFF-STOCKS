"""
Unit tests for the Probabilistic / Deflated Sharpe Ratio tooling.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from research.deflated_sharpe import (
    sharpe_ratio,
    probabilistic_sharpe_ratio,
    expected_max_sharpe,
    deflated_sharpe_ratio,
    variance_of_trial_sharpes,
)


class TestSharpeRatio:
    def test_zero_for_no_dispersion(self):
        assert sharpe_ratio([0.01, 0.01, 0.01]) == 0.0

    def test_sign_and_scale(self):
        rng = np.random.default_rng(0)
        r = rng.normal(0.001, 0.01, 5000)
        sr = sharpe_ratio(r)
        assert sr == pytest.approx(r.mean() / r.std(ddof=0), rel=1e-6)
        assert sharpe_ratio(-r) == pytest.approx(-sr, rel=1e-6)


class TestProbabilisticSharpe:
    def test_psr_monotonic_in_sr(self):
        a = probabilistic_sharpe_ratio(0.05, 0.0, n=250)
        b = probabilistic_sharpe_ratio(0.15, 0.0, n=250)
        assert b > a

    def test_psr_half_at_benchmark(self):
        # When the estimate equals the benchmark, PSR = 0.5.
        assert probabilistic_sharpe_ratio(0.1, 0.1, n=250) == pytest.approx(0.5, abs=1e-9)

    def test_psr_grows_with_sample(self):
        small = probabilistic_sharpe_ratio(0.1, 0.0, n=30)
        large = probabilistic_sharpe_ratio(0.1, 0.0, n=2000)
        assert large > small > 0.5


class TestExpectedMaxSharpe:
    def test_single_trial_is_zero(self):
        assert expected_max_sharpe(1, 0.04) == 0.0

    def test_increases_with_trials(self):
        v = 0.04
        assert expected_max_sharpe(50, v) > expected_max_sharpe(5, v) > 0.0


class TestDeflatedSharpe:
    def test_deflation_lowers_significance(self):
        rng = np.random.default_rng(1)
        r = rng.normal(0.0008, 0.01, 500)   # mildly positive edge
        res = deflated_sharpe_ratio(r, n_trials=1)
        res_many = deflated_sharpe_ratio(r, n_trials=50)
        assert res_many.dsr < res.dsr
        assert 0.0 <= res_many.dsr <= 1.0

    def test_strong_signal_high_psr(self):
        rng = np.random.default_rng(2)
        r = rng.normal(0.003, 0.008, 1000)  # strong edge
        res = deflated_sharpe_ratio(r, n_trials=1)
        assert res.psr > 0.99

    def test_var_of_trials(self):
        assert variance_of_trial_sharpes([0.1]) == 0.0
        assert variance_of_trial_sharpes([0.1, 0.2, 0.3]) == pytest.approx(0.01, rel=1e-9)
