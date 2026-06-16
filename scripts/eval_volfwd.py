"""
OOS evaluation of a VolFwd-retrained checkpoint against the pre-registered bar:
PARTIAL cross-sectional rank-IC of the model vs realized forward vol, CONTROLLING for
the strong vol baseline [Residual_Sigma + HAR trail 5/20/60], on 2025 and 2026.

Bar (pre-registered): partial rank-IC > 0.05, t > 3, holds in 2026.
GBM probe reference: +0.067 (2025), +0.068 (2026).
"""
import sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

sys.path.insert(0, "src")
from model import ETFForecaster
from phase5.config import TrainingConfig
from phase5.dataset import ETFDataset

H = 5
ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/fold4_best.pt"
cfg = TrainingConfig()
path = f"data/output/Processed_Features_{cfg.sector_name}.parquet"

data = pd.read_parquet(path)
tickers = sorted(t for t in data.index.get_level_values("Ticker").unique())
n = len(tickers)

ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
n_feat = ck.get("n_input_features", 6)
extra = ("HARv5_Norm", "HARv20_Norm", "HARv60_Norm") if n_feat == 9 else ()

ds = ETFDataset(data, window_size=cfg.window_size, forecast_horizon=H, n_max=n,
                cumulative_target=False, target_column="VolFwd", abs_target=False,
                extra_feature_cols=extra)

model = ETFForecaster(n_assets=n, sub_embed_dim=16, n_input_features=n_feat, spatial_heads=1,
                      temporal_heads=1, n_experts=4, expert_hidden=[256, 128], dropout=0.1)
model.load_state_dict(ck["model_state_dict"])
model.eval()
print(f"loaded {ckpt_path}  (epoch {ck.get('epoch')}, val_auc {ck.get('best_score')})")

# inference over every window → pred per decision date
preds = {}
with torch.no_grad():
    for i in range(len(ds)):
        feats, mask, sg, sl, hu, tg, am = ds[i]
        out, *_ = model(feats.unsqueeze(0), mask.unsqueeze(0), sl.unsqueeze(0),
                        hurst=hu.unsqueeze(0), training=False,
                        sigma_gate=sg.unsqueeze(0), active_mask=am.unsqueeze(0))
        dec_date = ds.dates[i + cfg.window_size - 1]
        # z_pred = pred / sigma — the model's orthogonal (pre-rescale) vol-surprise
        # score. Ranking by the sigma-rescaled `out` re-injects sigma and swamps the
        # orthogonal signal; z_pred is the fair test of skill beyond vol.
        z = out[0, 0, :].numpy() / np.clip(sl.numpy(), 1e-8, None)
        preds[dec_date] = z
pred_df = pd.DataFrame(preds, index=ds.tickers).T  # rows=date, cols=ticker
pred_df.index.name = "Date"

# realized forward vol + vol-baseline panels (decision-date aligned)
res_w = data["Residual"].unstack("Ticker")
sig_w = data["Residual_Sigma"].unstack("Ticker")
sq = res_w ** 2
rv_fwd = np.sqrt(sq.shift(-1).rolling(H).sum().shift(-(H - 1)) / H)   # decision day t -> t+1..t+H
har = {w: np.sqrt(sq.rolling(w).mean()) for w in (5, 20, 60)}

BASE_panels = {"sig": sig_w, "h5": har[5], "h20": har[20], "h60": har[60]}


def partial_ic(year):
    dates = [d for d in pred_df.index if pd.Timestamp(d).year == year]
    raw, base_ic, part = [], [], []
    for d in dates:
        if d not in rv_fwd.index:
            continue
        cols = [t for t in pred_df.columns if t != "SPY"]
        p = pred_df.loc[d, cols]
        y = rv_fwd.loc[d, cols]
        B = {k: v.loc[d, cols] for k, v in BASE_panels.items()}
        m = p.notna() & y.notna() & pd.DataFrame(B).notna().all(axis=1)
        if m.sum() < 6:
            continue
        rp, ry = rankdata(p[m]), rankdata(y[m])
        Bmat = np.c_[np.ones(m.sum()), *[rankdata(B[k][m]) for k in B]]
        raw.append(np.corrcoef(rp, ry)[0, 1])
        base_ic.append(np.corrcoef(rankdata(B["h20"][m]), ry)[0, 1])
        pr = rp - Bmat @ np.linalg.lstsq(Bmat, rp, rcond=None)[0]
        yr = ry - Bmat @ np.linalg.lstsq(Bmat, ry, rcond=None)[0]
        part.append(np.corrcoef(pr, yr)[0, 1])

    def stat(a):
        a = np.array([x for x in a if x == x])
        return a.mean(), a.mean() / (a.std(ddof=1) / np.sqrt(len(a))), (a > 0).mean(), len(a)

    return stat(raw), stat(base_ic), stat(part)


print(f"\n{'OOS':<8}{'model raw':>22}{'HAR-rv20 base':>22}{'PARTIAL(skill)':>24}")
for yr in (2025, 2026):
    r, b, p = partial_ic(yr)
    print(f"{yr:<8}"
          f"  IC={r[0]:+.4f} t={r[1]:+.1f}"
          f"   IC={b[0]:+.4f} t={b[1]:+.1f}"
          f"   IC={p[0]:+.4f} t={p[1]:+.1f} %>0={p[2]*100:.0f}% n={p[3]}")
print("\nBAR: partial IC > 0.05, t > 3, holds 2026   |   GBM probe ref: +0.067 / +0.068")
