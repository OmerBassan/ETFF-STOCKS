# Backtest.md — Backtesting Framework & Trading Thesis

## Overview

Phase 6 converts trained model predictions into a simulated trading book and measures performance on an out-of-sample period. It wires together: inference → signal construction → portfolio sizing → backtest engine → performance reporting.

The framework tests three strategies against each other, evaluates statistical significance with selection-bias correction (Deflated Sharpe Ratio), and checks a set of hard business criteria (Sharpe > 1.5, |beta| ≤ 0.20, beats baseline).

---

## Trading Thesis

### What the Model Predicts

Each trading day the model produces a **40-day cumulative residual Z-score forecast** per asset — a prediction of how much the asset will outperform or underperform its peers and the market over the next 40 trading days, expressed in units of its own idiosyncratic volatility.

The critical word is **residual**. Phase 2 removes the market (SPY) return and the equal-weight sector peer return from each asset's raw returns before any modeling. What remains is the idiosyncratic, firm-specific price movement — the part that is not explained by broad market or sector drift. The model reasons in this factor-neutral space, which means:

- The signal is already market- and sector-neutral by construction
- No cross-sectional de-mean is needed before trading
- The book's P&L is driven by firm-specific alpha, not factor exposure

### The Strategy in Plain Terms

**Long firms the model expects to have abnormally high idiosyncratic returns; short firms the model expects to have abnormally low idiosyncratic returns.** The position size of each name is proportional to the strength of the forecast divided by that name's idiosyncratic variance — allocating more capital to high-conviction, lower-noise predictions and less to uncertain or volatile ones (Kelly-spirit sizing).

The positions are held for 40 days (matching the forecast horizon) and entered as **overlapping tranches**: a new set of weights is computed every day, but the live portfolio at any moment is the equal-weight average of the last 40 days' weight snapshots. This smooths turnover and prevents the entire book from turning over at once.

### Why This Works (Thesis)

1. **Cross-sectional signal:** At any point in time, the model ranks all assets by their idiosyncratic forecast. The long book holds the top-ranked names; the short book holds the bottom-ranked names. Predicting the direction of any single stock is hard; predicting the *relative* ordering within a cross-section is more tractable because factor effects cancel across the book.

2. **Horizon (UNDER REVISION):** The 40-day cumulative residual maximizes *measured* rank-IC, but a smoother (longer-horizon) target inflates IC mechanically. The 2026-06-10 audit (`MODEL_AUDIT_REPORT.md`) and replan show measured IC is **not** the same as harvestable edge: idiosyncratic-reversal profit concentrates in the first ~month and decays toward zero by ~2 months, while beta-drift over the hold grows with horizon — so 40d may be the worst of both. The deployable horizon is being chosen empirically by **net hedged-space Sharpe across a {3,5,10,21,40}-day sweep**, not by IC.

3. **Idiosyncratic vol sizing:** Kelly-spirit weights (`w_i ∝ forecast_i / σ_i²`) naturally size down names with high idiosyncratic uncertainty and size up names where the model's conviction is high relative to the noise level. This is the optimal sizing rule when the signal-to-noise ratio is known.

4. **Beta neutralization:** After Kelly sizing, a post-hoc residualization strips any residual market beta from the weight vector so the book does not accidentally become a disguised long-market position.

---

## Signal Construction

### Residual Space

The alpha input is the model's `pred_day40` column — the predicted 40-day cumulative residual Z-score per asset. SPY is excluded from the tradeable book (its residual ≈ 0 by construction) but kept as the market proxy for beta calculation.

Cells where `Mask = 0` (pre-IPO, data gap, or the first 180 days of history before the model has a full lookback window) are zeroed out — those names do not appear in the portfolio on those days.

### Event Gating — Disabled by Default

An earlier design gated trading on "shock days" — days where at least one asset's `Residual_Normalized` exceeded ±2σ. The idea was that large idiosyncratic shocks are the regime where mean-reversion is strongest. In practice, this gate was the **primary backtest destroyer**: it concentrated the book in the post-shock reversion regime, which inverted hit-rate (from ~50% to 35%) and degraded Sharpe in every tested sector. It is permanently disabled; `--no-event-gating` is now a no-op flag kept for A/B comparisons.

### Confidence Gate

An optional daily filter that zeros the entire alpha vector on days where the model's conviction is below a rolling percentile threshold:

- **`pred_spread`** (default): cross-sectional standard deviation of the active alpha on a given day. High spread → the model strongly disagrees across assets → high conviction.
- **`dispersion`**: rolling mean of `Residual_Normalized` cross-sectional std over the past 20 days.
- **`both`**: both metrics must exceed their respective thresholds.

`--confidence-threshold 0.25` means "trade only on days where `pred_spread` is in the top 75th percentile historically." Days that fail the filter are skipped; the overlapping tranches from prior days continue to provide market exposure during quiet periods.

---

## Portfolio Construction

### Kelly Sizing (default)

```
tilt_i  =  alpha_i / sigma_i²          # inverse-variance weighted forecast
weights = dollar_neutral(tilt)          # Σw = 0
weights = clip(weights, ±max_weight)    # per-name soft cap: 0.20
weights = rescale to gross_exposure=1   # Σ|w| = 1  (0.5 long + 0.5 short)
```

Kelly sizing keeps the full magnitude of the forecast, not just its rank. A name predicted to move 3σ gets three times the weight of a name predicted to move 1σ, all else equal. Dollar-neutrality (`Σw = 0`) removes net directional bias; the gross exposure target (`Σ|w| = 1`) normalizes position scale across days.

### TopK Sizing (alternative)

Ranks assets by alpha, longs the top-k (default k=10), shorts the bottom-k, equal-weight. Simpler and more comparable to rank-IC metrics, but discards all magnitude information.

### Beta Neutralization

After Kelly sizing, the weight vector is regressed on `[1, β_market]` (where β is computed from a 60-day trailing window) and the residual weights are kept. This ensures that no accidental net long/short beta sneaks into the book through cross-sectional alpha heterogeneity. The neutralization target is `|beta| ≤ 0.20`.

### Overlapping Tranches

```python
live_weights_t = mean(weights[t], weights[t-1], ..., weights[t-39])
```

Each day's signal is treated as a tranche that is held for `rebalance_horizon = 40` days. The live portfolio at time t is the equal-weight average of all open tranches. This mechanism:

- Reduces turnover by ~40x compared to full daily rebalancing
- Smooths the entry/exit so the portfolio is not entirely sensitive to the signal on any single day
- Naturally amortizes transaction costs across the hold period

---

## Backtest Engine

### Timing Convention

Weights decided at the close of day `t` earn the return realized from `t` to `t+1`. There is no look-ahead: the weight at `t` uses only information available at the close of `t`.

```
net_return_{t+1} = Σ_i w_{t,i} · r_{t+1,i} − turnover_t · cost_bps/10000
```

Transaction cost defaults to **5 bps one-way** per unit of gross turnover. At ~2–3% average daily turnover (from the overlapping tranche structure), this is approximately 0.1–0.15 bps per day drag.

### P&L Space

Three modes for booking returns:

| Mode | What is booked | Use case |
|------|---------------|---------|
| `return` (default) | Total log returns | Deployed reality — factor exposure not hedged |
| `residual` | Phase 2 factor-model residual | Ideal diagnostic — assumes costless perfect hedge |
| `hedged` | Causal reconstructed factor-neutral return | Real tradeable hedge using lagged betas, LOO peer mean |

The `hedged` mode uses 60-day trailing OLS betas (lagged by 1 day to avoid look-ahead), leave-one-out peer mean construction, and betas frozen at each 40-day rebalance date to prevent tracking error from beta drift during the hold window.

---

## Strategies

### Strategy 1 — Model Strategy (Main)

Uses the trained `ETFForecaster` predictions as alpha. All the mechanics above apply: Kelly sizing, beta neutralization, overlapping tranches, optional confidence gate.

### Strategy 2 — Naive Mean-Reversion Baseline

Memory-free rule: fade every >2σ idiosyncratic shock. A name that spikes ≥+2σ today is shorted tomorrow; a name that crashes ≤−2σ today is bought. No model, no rolling state, no tranche structure — it just trades whenever shocks appear and exits the next day.

This baseline answers: "does a simple contrarian rule beat the market without any ML at all?" It is a hard bar on days when shocks are frequent because the reversion regime is the regime it was designed for.

### Strategy 3 — 2026 YTD Live Multi-Sector (`main_backtest_2026.py`)

Runs the same model strategy across all four sectors (semiconductors, grid, regional banks, defense) from 2026-01-01 to today, treating the current mark-to-market price as the close. Per-sector results are reported alongside an equal-weight combined portfolio. This is the production-monitoring path.

---

## Confidence Threshold Results

Results below are from the **defense sector**, out-of-sample period 2025-01-03 → 2025-12-10, using the existing predictions checkpoint. Kelly sizing + beta neutralization + 40-day overlapping tranches + 5 bps one-way cost.

| Metric | Threshold 0.0 (all days) | Threshold 0.25 (top 75%) | Threshold 0.5 (top 50%) |
|--------|--------------------------|--------------------------|-------------------------|
| Annual Return | 0.90% | 0.88% | **1.39%** |
| Annual Vol | 9.65% | 8.58% | **7.43%** |
| Sharpe | 0.14 | 0.15 | **0.22** |
| Sortino | 0.22 | 0.21 | **0.29** |
| Max Drawdown | −9.17% | −6.48% | **−5.64%** |
| Beta | −0.13 | −0.13 | −0.13 |
| Hit Rate | 51.1% | 50.7% | 49.8% |
| Avg Turnover | 2.96% | 2.66% | **2.11%** |
| Active Days | 225 | 225 | 207 |
| DSR (12 trials) | 0.063 | 0.063 | **0.073** |

**Naive mean-reversion baseline (same period):** Sharpe 0.40, annual return 0.68%, vol 1.71%, beta −0.003, 74 active days.

### Observations

**Higher confidence threshold strictly dominates on risk-adjusted terms.** Moving from 0.0 to 0.5 cuts volatility from 9.65% to 7.43%, reduces max drawdown from −9.2% to −5.6%, and improves Sharpe from 0.14 to 0.22 — while also improving absolute annual return (0.90% → 1.39%). The confidence filter is not just reducing exposure; it is filtering out the lowest-quality signal days.

**The model is market-neutral at all thresholds.** Beta stays at −0.13 regardless of threshold, confirming that the beta-neutralization step is effective and the confidence gate does not inadvertently reintroduce factor exposure.

**The naive baseline outperforms the model on Sharpe (0.40 vs 0.14–0.22).** The baseline wins primarily because of dramatically lower volatility (1.71% vs 7–10%) — it trades only 74 days per year at very low gross exposure. The model trades more aggressively and continuously, producing higher gross returns (0.9–1.4% vs 0.68%) but proportionally higher vol. The model has a positive edge in absolute alpha (annual_alpha 0.043–0.047 vs 0.008 for baseline); the Sharpe disadvantage is a vol-scaling artifact of the continuous tranche structure vs the baseline's sparse trading.

**The Deflated Sharpe Ratio (DSR) is near zero (0.06–0.07) after correcting for 12 tested configurations.** This reflects that: (a) the raw Sharpe is already low, and (b) after selection-bias correction the statistical confidence is minimal. The results are consistent with a model that has a weak positive edge that has not yet been confirmed to significance.

---

## Success Criteria

The framework checks three hard criteria from the project's HW1 specification:

| Criterion | Target | Status (threshold=0.5) |
|-----------|--------|----------------------|
| Profitability | Sharpe > 1.5 **and** annual return > 0 | FAIL (Sharpe 0.22) |
| Market neutrality | \|beta\| ≤ 0.20 | PASS (beta −0.13) |
| Beats naive baseline | Model Sharpe > baseline Sharpe | FAIL (0.22 < 0.40) |

The model passes market neutrality robustly. Profitability and relative-to-baseline criteria currently **FAIL**. Per the 2026-06-10 audit (`MODEL_AUDIT_REPORT.md`), this is **not** a stale-checkpoint artifact (the checkpoint is fresh) — it reflects the real harvesting gap (residual alpha that cannot be hedged causally over a 40-day hold) and the fact that defense is the weakest sector probed. The active plan to clear Sharpe > 1.5 is the **multi-sector ensemble + dispersion/VIX regime gate** on tradeable (return/hedged-space) P&L; residual-space Sharpe is a circular diagnostic and is no longer reported as performance.

---

## CLI Reference

All commands run from the project root.

**Single-sector backtest (precomputed predictions):**
```bash
python -m src.phase6.main_backtest --data data/output/Processed_Features_<sector>.parquet
```

**Force fresh inference from checkpoint:**
```bash
python -m src.phase6.main_backtest --infer
```

**Confidence gate sweep:**
```bash
# All days (baseline)
python -m src.phase6.main_backtest --data ... --confidence-threshold 0.0

# Top 75% of days by conviction
python -m src.phase6.main_backtest --data ... --confidence-threshold 0.25

# Top 50% of days by conviction
python -m src.phase6.main_backtest --data ... --confidence-threshold 0.5
```

**Alternative configurations:**
```bash
# Equal-weight top-10 long/short instead of Kelly
python -m src.phase6.main_backtest --sizing topk

# Disable beta neutralization (A/B)
python -m src.phase6.main_backtest --no-beta-neutral

# Diagnostic: book P&L in ideal factor-hedged residual space
python -m src.phase6.main_backtest --pnl-space residual
```

**2026 YTD live backtest:**
```bash
# All four sectors, combined portfolio
python -m src.phase6.main_backtest_2026 --sectors all

# Specific sectors with confidence filter
python -m src.phase6.main_backtest_2026 --sectors semiconductors grid --confidence-threshold 0.25
```

**Outputs** are written to `data/output/backtest/`:
- `model_daily_returns.csv` — net daily returns
- `model_equity_curve.csv` — cumulative equity
- `baseline_daily_returns.csv` — naive baseline returns
- `summary.csv` — full metric bundle for both strategies
