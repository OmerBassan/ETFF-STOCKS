# Thesis: Panel Anomaly Detection on Idiosyncratic Residuals

**Project:** Generative ETF Forecaster — Phase 6 (Direction B)
**Current objective:** predict the **magnitude of idiosyncratic deviation** per name, per day,
and beat a naive trailing-vol baseline at flagging tomorrow's anomalous movers.
**Scored by:** ROC-AUC lift over the trailing-vol baseline (`src/phase6/anomaly_eval.py`) —
**not** Sharpe, not P&L.
**Model basis:** Spatio-temporal panel network on causal Avellaneda-Lee residuals, trained on
an Anomaly Hybrid Loss (weighted-BCE exceedance + focused margin-rank + top-K intensity anchor).

> **This document supersedes the trading thesis.** The earlier market-neutral StatArb framing
> (40-day hold, Kelly sizing, dollar-neutral construction, Sharpe target 1.5) is **exhausted** —
> see §1. The strategy no longer trades; it detects.

---

## 1. Why the Trading Thesis Was Abandoned

The original thesis was a market-neutral statistical-arbitrage book: decompose returns into
factor + idiosyncratic residual, fade the residual dislocation over a fixed 40-day hold, size
by Kelly inverse-variance, and neutralize beta in three layers. The goal was OOS portfolio
Sharpe > 1.5 (from a baseline 0.22).

That program ran to completion and **failed for a structural, not a tuning, reason:**

- **The residual is structurally short trailing drift.** Phase-2's residual is
  `r − α_trail − β·f` — it subtracts the rolling intercept. A reversion book that fades recent
  winners is therefore implicitly short the momentum/drift premium, and residual-space
  accounting never charges for it. Converting residual-space alpha (Sharpe +4 in residual
  space, 5/5 sectors) into tradeable total-return alpha leaked the entire mean as a drift toll
  (≈ −16 to −18 %/yr at the portfolio level).
- **The A7b λ-sweep is the final nail.** Sweeping `score = pred + λ·drift` over λ∈[0,5]: the
  alpha leg decays linearly (+13 → −11 %/yr) as the drift leg rises (−17 → +6 %/yr); they
  cross near λ≈3.5 where **both** are ≈0, and net hedged P&L is **negative at every λ**
  (range [−5.4 %, −3.3 %]/yr, best Sharpe −0.97). Reversion alpha and the momentum premium
  are mirror images: `Σw·(residual + drift) ≈ 0` for all weights. **No static combination of
  prediction and drift is tradeable** at this horizon/universe — the "valley of death."

The conclusion is recorded in [CLAUDE.md](../CLAUDE.md) and
[memory/project_current_state.md](../memory/project_current_state.md): backtest and
hyperparameter tuning are **off the table**. The only honest moves left are to change the
*objective* (this document) or change the *domain* (§9).

---

## 2. The Reframe: Magnitude of Idiosyncratic Deviation

Direction B keeps the model and the residual substrate but **changes what is predicted and how
it is judged.** Instead of forecasting the *signed* forward residual to trade it, the model now
forecasts the **magnitude** of the forward idiosyncratic deviation and is evaluated purely as a
panel anomaly detector — "which node is about to dislocate hard?"

This is a deliberately humbler claim than alpha. The literature verdict
([RESEARCH_NOTES.md](../RESEARCH_NOTES.md) §1) is blunt: standardized idiosyncratic magnitude
`|ε|/σ` is close to **unpredictable** cross-sectionally on daily equity OHLCV, and trailing-vol
baselines (EWMA / HAR-RV) are notoriously hard to beat with daily panels. So the bar is not
"make money" — it is "**produce a consistent positive ROC-AUC lift over trailing vol.**" Per
the literature, even a small-but-stable positive lift would be a significant result.

---

## 3. The Residual Substrate (Unchanged, Causal)

The model still operates on the Avellaneda-Lee idiosyncratic residual. Each stock's daily
return is decomposed as:

```
r_i,t  =  β_mkt · r_SPY,t  +  β_peer · r_peer,t  +  ε_i,t
```

- `β_mkt · r_SPY,t` — market factor exposure (S&P 500 via SPY)
- `β_peer · r_peer,t` — sector peer factor (equal-weight sector mean, **leave-one-out** so a
  name does not enter its own peer factor)
- `ε_i,t` — the idiosyncratic residual: what the stock did beyond its factor exposures

Factor betas are estimated on a **strictly causal** rolling OLS window ending at `t−1`, so no
day-`t` return information leaks into the residual at the decision date. (An earlier
non-causal window inflated metrics 3–4× in-sample; all parquets were regenerated on the causal
target.) `src/phase6/causal_guard.py` `assert_causal` gates every evaluation run.

The five sector parquets are **already built and must not be regenerated** — each carries the
causal `Residual` / `Residual_Sigma` plus `Wavelet_HF_Norm` (16 columns total). The anomaly
`abs()` is applied **in the dataset**, never baked into the parquet.

---

## 4. The Anomaly Target and the σ-Cancellation Insight

The training target is the **absolute 5-day forward cumulative residual**:

```
target_i,t  =  | Σ_{h=1..5} ε_{i,t+h} |          (target_column="Residual", abs_target=True)
```

The reframe is minimal by design — **no model surgery.** The key observation:

- The trainer feeds the loss a **Z-score target** (`target_z = target / σ`) and the loss
  re-normalizes the σ-scaled head output (`z_pred = pred / σ`). The σ **cancels**, so training
  already happens in standardized-surprise space ([engine.py](../src/phase5/engine.py),
  [loss.py](../src/phase4/loss.py)).
- Therefore the entire anomaly objective collapses to **setting the target to
  `|cumulative deviation|`** ([dataset.py](../src/phase5/dataset.py) `abs_target`, applied after
  the cumsum; features are untouched).
- At inference the σ-rescaled output reads as: **predicted forward |dev| =
  (vol baseline σ) × (model's `|m_z|` skill).** That is *exactly* the quantity that must beat
  the trailing-vol σ baseline. If the model adds nothing, its magnitude output is just a noisier
  copy of σ.

This is why the pre-anomaly (signed) checkpoint *lost* to the baseline: trained to rank signed
returns, its magnitude was `signed_norm_pred × σ` — a degraded σ, never a magnitude detector.

---

## 5. The Anomaly Hybrid Loss

Defined in [src/phase4/loss.py](../src/phase4/loss.py) `VectorTrendLoss`. All three active terms
operate in Z-score space and **pull in the same direction** — predict large for anomalous
assets. The directional-trading legacy (CCC, cosine-trend, cross-section variance, Pearson-IC,
MoE regime/diversity, and the diffuse τ=1.0 soft-rank Spearman) has been **purged**; those
kwargs are absorbed inertly so existing call sites still construct.

| Term | λ | Role |
|------|---|------|
| **L_bce** | 1.0 | **Exceedance classification.** Standardized realized magnitude is binarised at `bce_threshold` (anomaly = `|z| > 1.5σ`); the head output is the logit. `BCEWithLogitsLoss` with `pos_weight=10` heavily penalises *missed* anomalies, countering the class imbalance that would otherwise collapse the head to "predict 0". Directly optimises the exceedance objective we are judged on. |
| **L_rank** | 1.0 | **Focused pairwise margin ranking.** `MarginRankingLoss` (margin 0.5) over pairs drawn **only from the top 50 % of assets by realized magnitude** — no gradient spent ranking the noise floor. Replaces the saturating τ=1.0 soft-rank. |
| **L_hard** | 0.5 | **Top-K intensity anchor.** Huber hard-mining on the top-K largest-magnitude movers (100 % of the budget, no quiet-asset mining), giving the ordering a calibrated continuous scale. |

```
L  =  1.0 · L_bce  +  1.0 · L_rank  +  0.5 · L_hard
```

Component interaction (no conflicts): `L_bce` answers *is it an anomaly?*, `L_rank` answers
*which anomalies rank higher?* (focused on the real movers), `L_hard` answers *how intense is
it?*. The choice of weighted-BCE + focused margin-rank over the old soft-rank follows directly
from the literature verdict that τ=1.0 is too diffuse under low SNR (RESEARCH_NOTES §1 Q3).

---

## 6. Training & Selection

| Setting | Value | Source |
|---------|-------|--------|
| Window size | 180 days | `config.py` `window_size` |
| Forecast horizon | **5 days** (not 40 — the 40-day hold belonged to the dead trading thesis) | `config.py` `forecast_horizon` |
| Target | `Residual`, `abs_target=True` | `config.py` |
| Embargo | 5 days (= horizon, purged walk-forward; no target window straddles train→val) | `config.py` `embargo_days` |
| Validation | 5-fold purged walk-forward, 2021–2025 (val years 2021/22/23/24/25) | `config.py` `fold_configs` |
| **Selection metric** | **`val_auc`** — magnitude exceedance ROC-AUC on the 5-day head (mode=max). Chosen specifically to dodge the σ-cancellation trap that made `rank_ic_day5` reward the vol baseline itself. | `config.py` `selection_metric` |
| Early stop | `patience=15`, `min_delta=0.01` — set **above** the cross-sectional rank-metric SE (~0.18/day on N≈30) so early stop rides out epoch-to-epoch noise instead of chasing it | `config.py`; RESEARCH_NOTES Q4 |

Training strategy of record: **transductive single-sector** (Semiconductors / SOXX) — highest
cross-sectional dispersion and clear Fabless→Foundry→Equipment structure. Multi-sector "Houses"
were rejected for this PoC (cross-sector generalization is an unnecessary penalty under low SNR;
the eventual pivot domain is deployed transductively anyway).

---

## 7. The Decision Gate: Lift Over Trailing Vol

The single Go / Pivot criterion is computed by
[src/phase6/anomaly_eval.py](../src/phase6/anomaly_eval.py) in **abs-truth mode** (the default):

1. Score the realized `|H-day forward cumulative residual|` panel with the model's σ-rescaled
   magnitude output → **model magnitude ROC-AUC**.
2. Score the *same* realized panel with a decision-time vol column (`Residual_Sigma`) → **naive
   trailing-vol ROC-AUC**.
3. `lift = model_AUC − vol_AUC`. The harness prints a side-by-side `DECISION GATE` line and
   labels `lift > 0.02` as **DYNAMIC skill**, otherwise **mostly STATIC vol — no dynamic edge.**

This honesty check exists because a high `|pred|` AUC can be *static* (σ-rescale makes `|pred|`
track each asset's persistent vol) rather than *dynamic* anomaly timing. The vol baseline is
the control that catches it — and it caught the pre-anomaly checkpoint everywhere
(model vs naive-vol: utils .79/.87, semis .55/.67, grid .70/.82, defense .66/.75, banks
.55/.60 → **lift −0.05 .. −0.13 on all 5 sectors**).

The harness also reports two diagnostics that do **not** decide the gate: Precision@K
(top/bottom-K overlap + tail-landing) and regime-conditioned Rank-IC (per-day cross-sectional
IC stratified by dispersion tercile).

**Success criterion:** after a retrain *for this objective*, the magnitude ROC-AUC lift turns
**positive** and holds. (CPU smoke pre-GPU is encouraging but not decisive: `val_auc` climbs to
0.573 and is still rising on the high-dispersion 2025 fold, vs decay on the calm 2021 fold.)

---

## 8. Status & Remaining Action

Per [CLAUDE.md](../CLAUDE.md): **all code is shipped, CPU-smoked, and tested.** The only
remaining action is the **GPU retrain** (5 folds, anomaly config), then per sector:

```bash
python -m src.phase6.anomaly_eval --data <sector> --infer      # abs-truth is the default
```

Parquets are done — do **not** regenerate them.

---

## 9. Kill Criterion / Pivot

If the magnitude lift **stays ≤ 0 after a retrain for this objective**, the conclusion is that
the architecture genuinely cannot beat trailing vol on daily equities — the predictability
ceiling, not a bug. The branch is then **not** more tuning but a **domain change** to a
high-SNR setting:

- **Grid / datacenter sensor anomaly detection.** Deterministic physics raise the SNR
  dramatically: naive control-chart / trailing-vol baselines sit ≈ 0.80 AUC and
  spatio-temporal transformers (this exact architecture class) routinely reach 0.95+. The
  evaluation harness already scores any panel, so the model transfers directly.

Otherwise, stop with a clean, honest negative result. Do **not** revert to backtest or
hyperparameter tuning.

---

## 10. Summary: What It Is and Is Not

| Attribute | Description |
|-----------|-------------|
| **Objective** | Predict per-name 5-day forward **|idiosyncratic deviation|** (magnitude) |
| **Judged by** | ROC-AUC lift over the `Residual_Sigma` trailing-vol baseline (`anomaly_eval.py`) |
| **Substrate** | Causal Avellaneda-Lee residual `ε = r − β_mkt·r_SPY − β_peer·r_peer` (leave-one-out peer) |
| **Loss** | Anomaly Hybrid: `1.0·L_bce(pos_weight=10, thr=1.5σ) + 1.0·L_rank(top-50 %, margin 0.5) + 0.5·L_hard` |
| **Horizon** | 5 days (embargo 5; the 40-day hold was the dead trading thesis) |
| **Selection** | `val_auc` (max), patience 15, min_delta 0.01 |
| **Universe** | Transductive single sector (SOXX / Semiconductors); 5 sector parquets available |
| **Decision gate** | Magnitude lift > 0 (and ideally > 0.02 = "dynamic skill") |
| **Pivot if ≤ 0** | High-SNR grid/datacenter telemetry, or stop with a negative result |

**What this is not:**
- **Not a trading strategy.** No sizing, no neutralization, no Sharpe/drawdown — those live in
  `main_backtest.py` and are intentionally untouched so the A4/A5/A7 receipts stay reproducible.
- **Not the signed-return / mean-reversion model.** That objective inverted OOS and is purged
  from the loss.
- **Not a magnitude detector by accident.** The target is explicitly `|deviation|`; the σ
  baseline is the control that proves any skill is dynamic, not static vol.
- **Not allowed to drift back to backtest/hyperparameter tuning** — that avenue is exhausted.
