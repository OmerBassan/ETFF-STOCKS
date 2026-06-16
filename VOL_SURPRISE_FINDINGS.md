# Vol-Surprise Investigation — Findings & Decision Log

**Sector:** semiconductors (SOXX) · **Window:** 180d · **Horizon:** 5d · **Dates:** 2026-06-14 → 2026-06-15

This document summarizes a focused investigation that started from "test the trained model
`best_model.pt`" and ended with a validated, shippable result. The short version:

> **The original spatio-temporal transformer is a learned volatility proxy that does not beat the
> trailing-vol baseline. We found a real, stable, out-of-sample signal — forward idiosyncratic
> *vol surprise* — but it is captured by a simple gradient-boosted tree (+0.067 rank-IC beyond a
> strong HAR baseline), NOT by the transformer (which fails on it across every variant we tried).
> The architecture, not the signal, was the bottleneck.**

---

## 0. Plain-language explainer (read this first)

**What is HAR?** *Heterogeneous AutoRegressive* — the standard, hard-to-beat volatility
baseline. The idea is simple: "best guess for next week's vol = a smart blend of how
volatile the stock has been over the last **5 / 20 / 60 days**." Short + medium + long
memory mixed. In the code these are `trail_rv5/20/60` (plus `Residual_Sigma`, an EWMA vol
forecast). **If a model can't beat HAR, it has learned nothing new about volatility.**

**What is IC?** *Information Coefficient* — how well the model's daily **ranking** of stocks
(by predicted vol) matches what actually happened. 0 = no skill; higher = better ranking.
The catch: raw IC is **cheap**. Just predicting "volatile stocks stay volatile" (copying HAR)
already scores raw rank-IC ≈ 0.41. That's persistence everyone knows — not skill.

**What is partial IC?** The honest metric. It mathematically **removes everything the vol
baseline (HAR + sigma) already explains** from both the prediction and the outcome, then
measures the leftover correlation. In other words: *"I give you zero credit for knowing
volatile stocks stay volatile — show me you know something extra."* Partial IC is that extra.
→ So **+0.41 raw IC is unimpressive, but +0.05 partial IC is the real prize** (pure new signal).
(`t > 3` ≈ "almost certainly not luck". The pre-set bar was: partial IC > 0.05, t > 3, holds OOS.)

**The result in one breath:**
1. **The signal is real and stable** — across *six* separate out-of-sample years (2021–2026),
   a simple gradient-boosted tree always added genuine skill beyond HAR (partial IC +0.04 to
   +0.07 every year, pooled **+0.053, t≈10**). Not one lucky year.
2. **What drives the extra skill: trading VOLUME** — it carries vol-surprise info that
   recent-volatility history (HAR) doesn't.
3. **What kind of skill:** good at the *broad ranking* ("which names are likelier than the
   baseline expects to get jumpy"), but **not** sharp enough to pinpoint the exact few that
   spike hardest (the "surprise tail" scored ≈ random). It's a ranking edge, not a precise alarm.
4. **Big picture:** the vol-surprise signal genuinely exists and a simple tree captures it,
   while the heavyweight transformer couldn't — **the architecture was the limit, not the data.**

---

## 1. Starting point — what `best_model.pt` is

- Checkpoint: fold 4, epoch 12, **selected on `val_auc = 0.643`** (the magnitude-exceedance ROC-AUC,
  the project's stated success metric). ~64K params, single head, `abs_target` on `|Residual|`.
- The success gate (per `CLAUDE.md`): **ROC-AUC lift of predicted `|Residual|` over a trailing-vol
  baseline** — *not* P&L. The trading thesis was already retired (OOS Sharpe ~0.22).

## 2. First diagnosis — the model ties the vol baseline

Evaluating the **faithful** predictions (see §7 gotcha #1) on the true OOS window (2025-01 → 2026-06,
330 days):

| Metric | Model | Trailing-vol baseline (`Residual_Sigma`) | Lift |
|---|---|---|---|
| Magnitude tail ROC-AUC | 0.679 | 0.677 | **+0.002** |
| Cross-sectional rank-IC vs `\|Residual\|` | +0.215 | +0.213 | ~0 |

- The model's rank-IC is **94% explained by trailing vol**. After partialling σ out, the residual
  edge is only **+0.034 (t=3.4)**.
- **Conditional breakdown** of that +0.034 edge: diffuse, decaying (2026 not significant), and
  *negative* exactly post-shock (the anomaly regime). It lives in quiet/mid-vol names — the opposite
  profile of an anomaly detector.

**Conclusion:** on its own gate, the model is a **Pivot**, not a Go. It rediscovered volatility.

## 3. The decision — pivot the target to escape the σ-cancellation trap

Root cause: predicting `|Residual|` (or `|Residual|/σ`) targets a quantity dominated by the very
thing the baseline already knows (trailing vol). Fix: target the part the baseline *can't* forecast —
the **vol surprise**: realized forward 5-day idiosyncratic vol vs the decision-time EWMA forecast.

Pre-registered Go/No-Go bar (set **before** retraining):
> partial rank-IC vs forward vol, controlling a **strong** vol baseline, **> 0.05, t > 3, and holds in 2026**.

## 4. Feasibility probe — the target is predictable

`scripts/probe_vol_innovation.py` — a cheap GBM on the existing features + cross-sectional context,
scored leak-free (target = clean realized forward vol; skill = **partial** rank-IC controlling for
`[Residual_Sigma + HAR trailing vol 5/20/60d]`).

| OOS | Model raw | Strong HAR baseline | **Skill beyond HAR (partial)** |
|---|---|---|---|
| 2025 | +0.411 | +0.311 | **+0.067 (t=5.2)** |
| 2026 | +0.403 | +0.373 | **+0.068 (t=3.9)** |

Both clear the bar. ~Half the naive edge was just "trailing realized vol beats the `Residual_Sigma`
column" (a free baseline upgrade); the remaining **+0.067 is genuine beyond-HAR signal, stable, and
does not decay** — roughly double the old target's +0.034.

## 5. Transformer retrain — it cannot capture the signal

Wired the `VolFwd` target through the existing machinery (additive parquet columns; the engine's
`target_z = VolFwd/σ` becomes the vol *ratio* = surprise, so the rank-IC loss ranks surprise). Retrained.

Honest metric = the model's **pure orthogonal score `z_pred = pred/σ`** (ranking by the σ-rescaled
output re-injects σ and masks skill). Result:

| Model (same target, same OOS) | Skill 2025 | Skill 2026 |
|---|---|---|
| **GBM** (reference) | **+0.067 (t=5.2)** | **+0.068 (t=3.9)** |
| Transformer, 6-feat, 35 epochs | −0.031 | −0.017 |
| **Transformer + HAR inputs, 9-feat** | **−0.142 (t=−12)** | **−0.118 (t=−7)** |

The time-boxed retry (giving the transformer explicit multi-horizon realized-vol inputs — the thing
the GBM had) made it **worse**: best epoch = 1 then frozen, model collapsed to ~constant so
`z_pred ≈ const/σ` (inverse vol, strongly anti-correlated with forward vol).

**Triple-confirmed:** the spatio-temporal transformer reproduces vol *level* (raw IC ~0.41) but
extracts **no** reliable orthogonal vol-surprise signal — across the original target, the new target,
short and long training, and with/without HAR features.

## 6. The deliverable — GBM, walk-forward validated

`src/phase6/gbm_volfwd.py` (`python -m src.phase6.gbm_volfwd`) — production version of the probe with
honest expanding walk-forward (retrain each year, predict that year):

- **Partial IC positive on all 6 OOS folds 2021→2026** (0.039–0.068, every fold t ≥ 3.0).
- **Pooled all-OOS partial IC = +0.0531, t = +9.9**, 60% of days > 0. The probe wasn't a lucky split.
- **Permutation importance on the OOS partial IC** (skill beyond vol, not built-in vol-level
  importance): top orthogonal drivers are **`Volume_Normalized` (#1, +0.020)**, `trail_rv60`,
  `trail_rv5`, `Sigma`, `Hurst` — i.e. **volume carries vol-surprise information beyond trailing vol.**
- **Phase-6 anomaly metrics** (`anomaly_metrics.py`), two framings:
  - RAW (pred vs realized vol): tail-AUC 0.73, strong Precision@K — but that's mostly vol *level*.
  - SURPRISE (both residualized vs the vol baseline): regime-IC **+0.046, t=17.6**, positive in all
    dispersion terciles (strongest in high-dispersion), **but surprise tail-AUC ≈ 0.50**.
  - Interpretation: the skill is in the **broad cross-sectional ranking** of which names are
    more/less volatile than EWMA expects — *not* in pinpointing the exact top-decile surprise.
- CSVs: `data/output/backtest/anomaly_eval/gbm_volfwd_{partial_ic,perm_importance,anomaly_metrics}.csv`.

## 7. Methodological notes & gotchas (don't re-trip these)

1. **The committed `Predictions_*.parquet` are STALE/signed.** Scoring them gave a false "inverted,
   dead model" (AUC 0.567, rank-IC −0.05). Always regenerate from the checkpoint (`--infer`) before
   concluding anything. Faithful inference gave AUC 0.679, rank-IC +0.215.
2. **Score the orthogonal `z_pred = pred/σ`, not the σ-rescaled output.** Ranking by the rescaled
   output re-injects σ and can manufacture or mask apparent skill.
3. **Vol-surprise targets self-leak if σ is in both the target denominator and the features.** Use a
   clean observable target (realized forward vol) and measure skill as **partial** rank-IC controlling
   a *strong* vol baseline (HAR 5/20/60 + the σ column), not just the σ column.
4. **Causality preserved throughout:** features use data ≤ t; targets use `Residual[t+1..t+H]` only.
   Parquet columns are **additive** — the finalized causal residual construction was never regenerated.

## 8. Recommendation

**Ship the GBM as the result.** It beats the vol baseline on a clean, stable, leak-free OOS signal —
the success the project set out to find. Frame the transformer's failure as the finding:

> *Forward idiosyncratic vol surprises are predictable beyond HAR (+0.053 pooled OOS rank-IC, positive
> on all 6 folds 2021–2026), driven notably by volume, by a simple cross-sectional learner — while a
> heavyweight spatio-temporal transformer fails to capture them. The architecture, not the signal, was
> the limiter.*

Open options if desired (not required): a genuinely *structural* transformer change (drop the
σ-rescale that lets it cheat; select on a partial-IC metric instead of vol-contaminated `val_auc`);
extend the GBM to other sectors; or write up as-is.

## 9. Artifacts

| File | Purpose |
|---|---|
| `src/phase6/gbm_volfwd.py` | **Deliverable** — walk-forward GBM, importances, anomaly metrics |
| `scripts/probe_vol_innovation.py` | Original cheap feasibility probe |
| `scripts/add_volfwd_target.py` | Adds `VolFwd`/`VolFwd_Sigma` target columns (additive) |
| `scripts/add_har_channels.py` | Adds `HARv5/20/60_Norm` input channels (additive) |
| `scripts/train_fold4_har.py` | Time-boxed fold-4 transformer retry (9 inputs) |
| `scripts/eval_volfwd.py` | OOS partial-IC eval of a VolFwd checkpoint |
| `checkpoints/fold4_best.pt`, `fold4_har_best.pt` | Retrained transformers (both fail the bar) |
| `data/output/Processed_Features_semiconductors.parquet.bak` | Pre-experiment backup |
| `src/phase5/config.py` | Switched to `target_column="VolFwd"`, `cumulative_target=False`, `abs_target=False` |

**Headline numbers:** old transformer lift over vol **+0.002** · old orthogonal edge **+0.034** ·
GBM vol-surprise skill **+0.067 (probe)** / **+0.053 pooled walk-forward** · transformer on new target
**−0.03 to −0.14**.
