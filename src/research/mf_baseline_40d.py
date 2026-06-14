"""
Model-free mean-reversion baseline at H=40 — net-of-cost confirmation.

Answers: does the 40-day post-shock reversion Sharpe (~0.5-1.0 from the event study)
survive 5 bps one-way costs? If yes, the retrain target is confirmed and we proceed
to Colab. If not, we have a cost problem before we even touch the model.

Runs four scenarios per sector:
    H=1  / 0 bps   — raw daily signal (upper bound, unrealistic)
    H=1  / 5 bps   — daily with realistic costs (shows cost drag at high turnover)
    H=40 / 0 bps   — reversion strength at the target horizon, pre-cost
    H=40 / 5 bps   — the KEY number: does the strategy survive costs?

P&L space: residual (idealized perfect hedge) — matches the event-study metric.

Run from the project root:
    python -m src.research.mf_baseline_40d
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from phase6.engine import run_backtest


SECTORS = {
    "grid":           "data/output/Processed_Features_grid.parquet",
    "semiconductors": "data/output/Processed_Features_semiconductors.parquet",
    "regional_banks": "data/output/Processed_Features_regional_banks.parquet",
}

# Config mirrors BacktestConfig defaults where applicable
SIGMA_THRESHOLD = 2.0
TOP_K           = 5       # smaller k → cleaner signal per sector (sector N is ~20-57)
GROSS_EXPOSURE  = 1.0
COST_BPS        = 5.0
ANNUALIZATION   = 252
EXCLUDE         = {"SPY"}

# Use a long window to get reliable statistics (H=40 needs many non-overlapping periods)
# Full history on causal parquets; 2025 is fold-4's selection window (not clean OOS),
# but for this model-FREE diagnostic we just want the phenomenon, not OOS cleanliness.
HISTORY_START = "2017-01-01"   # after causal factor warm-up (~90d from first parquet date)
HISTORY_END   = "2025-12-31"


def load_sector(path: str):
    data = pd.read_parquet(path)
    dates = data.index.get_level_values("Date")
    data = data[(dates >= pd.Timestamp(HISTORY_START)) & (dates <= pd.Timestamp(HISTORY_END))]

    def wide(col, fill=0.0):
        return data[col].unstack("Ticker").fillna(fill)

    z_score  = wide("Residual_Normalized")
    mask     = wide("Mask")
    residual = wide("Residual")
    market_series = None
    if "SPY" in residual.columns:
        market_series = residual["SPY"]

    # Exclude SPY and any missing tickers
    tradeable = [c for c in mask.columns if c not in EXCLUDE]
    z_score  = z_score[tradeable]
    mask     = mask[tradeable]
    residual = residual[tradeable]

    return z_score, mask, residual, market_series


def _shock_entry_weights(z_score: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """
    Per-day entry signal: fade the shock. Each shocked asset gets weight ±1/n_shocked
    (dollar-neutral within the shocked set). Non-shocked assets get 0.
    This is the signal we'll HOLD for `horizon` days by rolling-sum accumulation.
    """
    valid = mask.astype(bool)
    z = z_score.where(valid).fillna(0.0)
    shock = z.abs() >= SIGMA_THRESHOLD
    # Fade signal: short the spike, long the crash
    raw = (-z.where(shock, 0.0))
    row_abs = raw.abs().sum(axis=1).replace(0.0, float("nan"))
    return raw.div(row_abs, axis=0).fillna(0.0)   # (Date x Ticker) unit-gross entries


def hold_h_days(entry: pd.DataFrame, hold: int) -> pd.DataFrame:
    """
    Composite weights: every shock entry is held for exactly `hold` trading days.
    Overlapping positions are averaged (each gets 1/n_overlapping weight so gross
    exposure stays at ~1.0 whenever at least one position is live).

    Implemented as a rolling window sum of entry signals (vectorised, O(T) not O(T*H)).
    """
    # Count of concurrent open positions at each date
    has_entry = (entry.abs().sum(axis=1) > 0).astype(float)
    n_open = has_entry.rolling(hold, min_periods=1).sum()           # how many entries overlap today
    # Sum of all entry signals over the past `hold` days (the active positions)
    rolled = entry.rolling(hold, min_periods=1).sum()
    # Normalise: divide by number of concurrent positions so gross = 1 when live
    denom = n_open.replace(0.0, float("nan"))
    composite = rolled.div(denom, axis=0).fillna(0.0)
    return composite


def run_scenario(z_score, mask, residual, market, horizon, cost_bps):
    entry   = _shock_entry_weights(z_score, mask)
    weights = hold_h_days(entry, horizon)
    return run_backtest(weights, residual, market_log_returns=market,
                        transaction_cost_bps=cost_bps,
                        annualization_factor=ANNUALIZATION)


def fmt_row(label, res):
    s = res.summary
    sharpe   = s.get("sharpe", float("nan"))
    ret      = s.get("annual_return", float("nan"))
    vol      = s.get("annual_vol", float("nan"))
    dd       = s.get("max_drawdown", float("nan"))
    turnover = s.get("avg_turnover", float("nan"))
    active   = s.get("n_active_days", 0)
    return (f"  {label:<22}  Sharpe={sharpe:+.2f}  ret={ret:+.1%}  "
            f"vol={vol:.1%}  dd={dd:.1%}  turn={turnover:.3f}  days={active}")


def main():
    print("=" * 72)
    print("MODEL-FREE MEAN-REVERSION BASELINE  H=40 net-of-cost check")
    print(f"Period: {HISTORY_START} to {HISTORY_END}   P&L space: residual (idealised)")
    print(f"Shock threshold: |z| >= {SIGMA_THRESHOLD}   top_k <= {TOP_K}   costs: {COST_BPS}bps one-way")
    print("=" * 72)

    all_h40_5bps = []

    for sector, path in SECTORS.items():
        parquet = Path(path)
        if not parquet.exists():
            print(f"\n[{sector}]  parquet not found: {parquet}")
            continue

        print(f"\n{'-'*72}")
        print(f"  SECTOR: {sector.upper()}")
        print(f"{'-'*72}")

        z, mask, resid, market = load_sector(str(parquet))
        n = len(mask.columns)
        k = min(TOP_K, max(1, n // 4))
        print(f"  Assets (excl SPY): {n}   top_k used: {k}   dates: {len(z)}")

        scenarios = [
            ("H=1  / 0 bps",  1,  0.0),
            ("H=1  / 5 bps",  1,  COST_BPS),
            ("H=40 / 0 bps",  40, 0.0),
            ("H=40 / 5 bps",  40, COST_BPS),
        ]

        for label, h, cost in scenarios:
            res = run_scenario(z, mask, resid, market, h, cost)
            print(fmt_row(label, res))
            if h == 40 and cost == COST_BPS:
                all_h40_5bps.append((sector, res.summary.get("sharpe", float("nan"))))

    print(f"\n{'=' * 72}")
    print("KEY RESULTS  (H=40 / 5bps — the target scenario):")
    for sector, sharpe in all_h40_5bps:
        verdict = "OK - proceed to retrain" if sharpe > 0.3 else "WEAK - investigate before spending GPU"
        print(f"  {sector:<20}  Sharpe={sharpe:+.2f}   {verdict}")
    print("=" * 72)


if __name__ == "__main__":
    main()
