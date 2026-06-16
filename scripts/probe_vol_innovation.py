"""
Feasibility probe for the Δσ (vol-innovation) target.

Question: is the forward 5-day idiosyncratic vol SURPRISE — realized fwd vol vs the
decision-time EWMA forecast (Residual_Sigma) — predictable CROSS-SECTIONALLY beyond
EWMA, in semis? The EWMA null has cross-sectional rank-IC = 0 by construction (it
forecasts no surprise ranking), so ANY reliable positive OOS rank-IC = beating it.

Cheap GBM stand-in for the transformer BEFORE committing to a multi-hour retrain.
Causal: features use data <= t, target uses Residual[t+1..t+H] only.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

H = 5
SECTOR = "data/output/Processed_Features_semiconductors.parquet"

f = pd.read_parquet(SECTOR)
f = f[f.index.get_level_values("Ticker") != "SPY"].copy()

res_w = f["Residual"].unstack("Ticker")
sig_w = f["Residual_Sigma"].unstack("Ticker")

# realized forward H-day idiosyncratic vol (decision day t -> over t+1..t+H)
fwd_var = (res_w**2).shift(-H).rolling(H).sum()          # sum_{t+1..t+H} resid^2, indexed at t? align below
# build it explicitly to avoid off-by-one: rv[t] = sqrt(mean(resid[t+1..t+H]^2))
sq = res_w**2
rv = np.sqrt(sq.shift(-1).rolling(H).sum().shift(-(H-1)) / H)   # value at t uses t+1..t+H

# CLEAN target = realized forward H-day idiosyncratic vol (a clean observable).
# The EWMA forecast (Residual_Sigma) is the baseline we must beat; skill is measured
# as PARTIAL rank-IC of the model vs rv CONTROLLING for sigma (no denominator leak).
y = rv.stack().rename("y")

# ---- features (all causal, <= t) ----
feat_cols = ["Return_Normalized", "Volume_Normalized", "Wavelet_Trend_Norm",
             "Wavelet_Medium_Norm", "Wavelet_Short_Norm", "Wavelet_HF_Norm",
             "Hurst", "Residual_Normalized", "Sigma", "Shock_Resid", "Residual_Sigma"]
X = f[feat_cols].copy()
# trailing realized vol (causal) and recent shock intensity
# HAR-style trailing realized idiosyncratic vol at 5/20/60d (causal) — these double
# as the STRONG vol baseline we must beat (not just the Residual_Sigma column).
for w in (5, 20, 60):
    X[f"trail_rv{w}"] = np.sqrt((res_w**2).rolling(w).mean()).stack()
X["abs_resnorm"] = f["Residual_Normalized"].abs()
# cross-sectional context per day (spatial proxy)
rn = f["Residual_Normalized"]
disp = rn.groupby(level="Date").std().rename("xs_disp")
shockrate = (rn.abs() >= 2).groupby(level="Date").mean().rename("xs_shockrate")
X = X.join(disp, on="Date").join(shockrate, on="Date")

df = X.join(y, how="inner").dropna()
dates = df.index.get_level_values("Date")
df["year"] = dates.year

tr = df[dates.year <= 2024]
te25 = df[dates.year == 2025]
te26 = df[dates.year == 2026]
fcols = [c for c in df.columns if c not in ("y", "year")]
print(f"train rows {len(tr)}  test2025 {len(te25)}  test2026 {len(te26)}  | {len(fcols)} features")

m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=400,
                                  l2_regularization=1.0, random_state=0,
                                  validation_fraction=0.1, early_stopping=True)
m.fit(tr[fcols].values, tr["y"].values)


# Strong vol baseline = best linear combo of [Residual_Sigma, HAR trail 5/20/60].
BASE = ["Residual_Sigma", "trail_rv5", "trail_rv20", "trail_rv60"]


def _ics(sub, kind):
    sub = sub.copy()
    sub["pred"] = m.predict(sub[fcols].values)
    ics = []
    for d, g in sub.groupby(level="Date"):
        if len(g) < 6:
            continue
        ry = rankdata(g["y"])
        rp = rankdata(g["pred"])
        if kind == "raw":
            ic = np.corrcoef(rp, ry)[0, 1]
        elif kind == "har":   # best single HAR baseline (trail_rv20) vs y
            ic = np.corrcoef(rankdata(g["trail_rv20"]), ry)[0, 1]
        else:  # partial: model vs y, controlling the FULL strong vol baseline
            B = np.c_[np.ones(len(g)), *[rankdata(g[c]) for c in BASE]]
            pr = rp - B @ np.linalg.lstsq(B, rp, rcond=None)[0]
            yr = ry - B @ np.linalg.lstsq(B, ry, rcond=None)[0]
            ic = np.corrcoef(pr, yr)[0, 1]
        if ic == ic:
            ics.append(ic)
    ics = np.array(ics)
    t = ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics)))
    return ics.mean(), t, (ics > 0).mean(), len(ics)


for label, sub in [("TRAIN(<=2024)", tr), ("OOS 2025", te25), ("OOS 2026", te26)]:
    print(f"  {label}")
    for kind in ("raw", "har", "partial"):
        m_ic, t, frac, n = _ics(sub, kind)
        tag = {"raw": "model raw     ", "har": "HAR-rv20 base ",
               "partial": "PARTIAL(skill)"}[kind]
        print(f"      {tag}  rank-IC={m_ic:+.4f}  t={t:+.1f}  %>0={frac*100:.0f}%  days={n}")
