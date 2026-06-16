"""
Add HAR realized-vol INPUT channels to the sector parquet (additive) for the
time-boxed transformer retry. These give the transformer the explicit multi-horizon
realized-vol features the GBM had (and the wavelet/volume channels lacked).

HARv{w}_Norm = standardized log trailing w-day realized idiosyncratic vol, causal at t.
Standardization uses TRAIN-ONLY (<=2024) global mean/std of log-vol → no look-ahead.
"""
import sys
import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else \
    "data/output/Processed_Features_semiconductors.parquet"
f = pd.read_parquet(path)
res_w = f["Residual"].unstack("Ticker")
sq = res_w ** 2

train_mask = res_w.index <= pd.Timestamp("2024-12-31")
for w in (5, 20, 60):
    rv = np.sqrt(sq.rolling(w).mean())
    logv = np.log(rv.clip(lower=1e-6))
    mu = logv[train_mask].stack().mean()
    sd = logv[train_mask].stack().std()
    norm = ((logv - mu) / sd).stack(future_stack=True)
    f[f"HARv{w}_Norm"] = norm.reindex(f.index).fillna(0.0).values
    print(f"HARv{w}_Norm: train mu(logv)={mu:.3f} sd={sd:.3f} | "
          f"range [{f[f'HARv{w}_Norm'].min():.2f}, {f[f'HARv{w}_Norm'].max():.2f}]")

f.to_parquet(path)
print(f"\nwrote {path}  (cols now {len(f.columns)})")
