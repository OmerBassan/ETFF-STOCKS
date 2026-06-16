"""
Add the forward-vol target columns to a sector parquet (ADDITIVE — the finalized
causal Residual construction is untouched). For the Δσ / vol-innovation retrain.

VolFwd[r]  = trailing H-day realized idiosyncratic vol ENDING at r
           = sqrt(mean(Residual[r-H+1 .. r]^2))
Stored this way so the dataset's forward read (rows t+1..t+H, take [-1]=row t+H)
reconstructs decision-day-t's FORWARD realized vol over t+1..t+H — strictly causal
w.r.t. the input window ending at t. (cumulative_target MUST be False.)

VolFwd_Sigma = Residual_Sigma (the decision-time EWMA vol forecast). The engine then
forms target_z = VolFwd / VolFwd_Sigma = the realized/forecast vol RATIO (the surprise,
~O(1)), so the rank-IC loss ranks vol SURPRISE and val_auc's (>1.5) label = a vol spike.
"""
import sys
import numpy as np
import pandas as pd

H = 5
path = sys.argv[1] if len(sys.argv) > 1 else \
    "data/output/Processed_Features_semiconductors.parquet"

f = pd.read_parquet(path)
res_w = f["Residual"].unstack("Ticker")
# trailing H-day realized vol ending at each row (causal at r); forward-aligned by the dataset
volfwd = np.sqrt((res_w**2).rolling(H).mean()).stack(future_stack=True).rename("VolFwd")

f = f.join(volfwd)
f["VolFwd_Sigma"] = f["Residual_Sigma"].values

# VolFwd is NaN for the first H-1 rows per ticker; the dataset fillna(0)s targets and
# training windows start well past warm-up, so this is harmless.
print("rows:", len(f), "| VolFwd NaN:", int(f["VolFwd"].isna().sum()),
      "| VolFwd describe:")
print(f["VolFwd"].describe().to_string())
f.to_parquet(path)
print(f"\nwrote {path} with VolFwd, VolFwd_Sigma (cols now {len(f.columns)})")
