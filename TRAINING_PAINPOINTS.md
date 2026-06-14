# TRAINING PAINPOINTS

Log of observed training issues (bad metrics, signal inversion, loss collapse,
routing failure, config drift, …) per CLAUDE.md. Each entry: fold/epoch, metric
snapshot, root-cause hypothesis, suggested fix.

> NOTE: this file is referenced by CLAUDE.md and by comments in
> `phase5/config.py`, `phase2/config.py`, `scripts/make_colab_notebook.py`, but it
> was missing from the repo until 2026-06-12 — earlier entries those comments cite
> (Phase-0, fold-4 LR collapse, 2026-06-07 horizon pivot, 2026-06-08 warmup fix)
> were lost. Reconstruct from git/comments if ever needed; new entries start here.

---

## 2026-06-12 — Colab multi-sector run launched with silently-wrong loss weights and sampler (audit C1/C2)

- **Fold/epoch:** affects ALL folds of the GPU retrain launched 2026-06-12 (run was
  started before the fix landed; restart required for the fix to apply).
- **Metric snapshot:** n/a — caught by code audit before metrics, not by metrics.
  Expected signature had it run to completion: train `l_dist`/`l_ccc` dominating the
  loss print (≈1.0-weighted) instead of the intended 0.1/0.3, and val Rank-IC
  overconfidence from overlapping-label batches.
- **Root cause:** two config-drift bugs at the Colab seam:
  1. `notebooks/train_colab.ipynb` constructed `VectorTrendLoss` without
     `lambda_dist`/`lambda_ccc` → constructor defaults 1.0/1.0 (pre-pivot Huber↔CCC
     gradient war) instead of `TrainingConfig` 0.1/0.3. The local trainer passed all
     weights, so local smoke tests could never catch it.
  2. `colab_utils/multisector_colab.py::make_multisector_loaders` constructed the
     train `SectorStratifiedSampler` without `sequential_bootstrap=True` →
     uniform `randperm` batching of overlapping 5-day labels (the exact
     overconfidence driver of `05_information_leakage.md`).
- **Fix applied (2026-06-12):** both call sites now pass the full weight set /
  bootstrap flags; the notebook additionally asserts `cfg.lambda_dist==0.1`,
  `cfg.lambda_ccc==0.3`, `cfg.lambda_rank_ic==1.5`, asserts criterion↔cfg weight
  equality per fold, and asserts `sequential_bootstrap=True` is present in the
  Drive copy of `make_multisector_loaders` (catches stale src uploads).
- **Lesson / prevention:** any config consumed through a kwargs-forwarding seam
  (notebook cell, generator script) must be asserted against the source-of-truth
  dataclass at runtime, not trusted to keyword defaults. Defaults on `VectorTrendLoss`
  still encode the LEGACY weighting — consider making its weight params required
  (no defaults) after the retrain settles (see REMEDIATION_PLAN item P6).

---

## 2026-06-12 — Retrain complete: folds 3-4 learned nothing, MoE redundant, backtest Sharpe -0.59 despite strong val Rank-IC

- **Fold/epoch:** folds 3 and 4 of the 5-fold multi-sector retrain (C1/C2 fixes live);
  backtest on `best_model.pt`, test_start=2025-01-01, 240 active days.
- **Metric snapshot:**
  - Fold 0: best ep10, val RankIC≈0.16, OOD≈0.07. Fold 1: best ep24, val≈0.20, OOD≈0.17.
    Fold 2: best ep14, val≈0.16, OOD≈0.15. All healthy.
  - Fold 3: `[BEST] improved by inf` at **epoch 1 only**, then 22 epochs flat → early stop
    at ep23. OOD/Def inverted: RankIC −0.0158, top10-bot10 −1.139%, ~Sharpe(H5) −3.34.
  - Fold 4: `[BEST]` at **epoch 1 only**, early stop ep23. OOD RankIC 0.20–0.21 throughout
    but val RankIC never improved >min_delta over warm-start.
  - Inference: `[MoE] gate usage [0.39, 0.66, 0.71, 0.47] spread 0.132, per-expert binary
    entropy 0.598` → experts redundant (low spread + high entropy).
  - Backtest: annual_return −9.5%, Sharpe −0.59, hit 45.4%, maxDD −29.9%, alpha −8.9%,
    PSR(0)=0.257, Deflated Sharpe=0.010 (bar 0.95). Baseline Sharpe −0.75 on 162 days.
- **Root cause hypothesis:**
  1. **Deployed weights are fold-2 vintage.** best.pt chain: fold4-ep1 ← fold3-ep1 ←
     fold2-ep14. Folds 3-4 contributed ~2 gradient epochs total; the model never fit the
     2024-25 regime, and fold 3's OOD inversion already flagged that its weights don't
     transfer forward.
  2. **Val ~Sharpe(H5) (+4 to +6) is a cost-free, overlap-inflated cross-sectional proxy**;
     it does not survive kelly sizing + beta-neutral + return-space PnL on truly unseen
     2025 data. Hit rate 54-59% (val) vs 45.4% (backtest) = sign-level non-transfer, not
     just attenuation.
  3. **min_delta≈0.01 on rank_ic_day5 + warm-start** makes later folds nearly impossible to
     improve: warm-started epoch 1 already sits at the plateau, so patience burns down from
     a standing start.
  4. MoE gates: all experts active at mid probabilities → routing collapse to redundancy;
     load-balancing/entropy regularization ineffective at these settings.
- **Suggested fix:**
  - Evaluate per-fold checkpoints on their own forward window (true walk-forward OOS
    Rank-IC per fold) before trusting any aggregate; consider selecting on a cost-aware
    portfolio metric instead of raw rank_ic_day5.
  - For warm-started folds, either lower min_delta / reset patience baseline to pre-warm-start,
    or train later folds longer with LR re-warm so they can actually adapt to the new regime.
  - Investigate fold-3 regime break (what changed in its val/OOD window) before any rerun.
  - Add an expert-diversity diagnostic to training (gate spread/entropy per epoch), and
    consider pruning to fewer experts or stronger orthogonality pressure.
  - Reconcile val ~Sharpe proxy with backtest PnL on a common window to locate the gap
    (costs? sizing? residual→return mapping? date alignment?) — a +4 val vs −0.6 realized
    gap is too large to be variance alone.

---

## 2026-06-13 — A4/A5/A7 execution-layer autopsy: the residual target's drift drag is unhedgeable; static fixes exhausted

- **Fold/epoch:** n/a — Phase 6 backtest analysis on the deployed checkpoint (no
  retrain). Sequence of CPU diagnostics (scripts/diag_a4_pnl_decomposition.py,
  diag_a5_dual_beta.py, diag_a7_drift_score.py, diag_a7b_lambda_sweep.py).
- **Metric snapshot:** residual-space 5-sleeve portfolio Sharpe +4.6 (real, DSR-
  adjacent) but EVERY tradeable space ≈ 0 to negative. A4 decomposition: hedge-leg
  drag −16.8%/yr ≈ Σw·trailing_drift exactly, per sector ±0.8%. A5 dual-beta
  neutralization: net β→0.01 (machine precision) but drag unchanged (−16.8%/yr).
  A7 drift re-inclusion (score = pred + H·drift): drift leg flipped +5.7%/yr but
  alpha leg collapsed +13.1→−10.6%/yr; net hedged −4.9%/yr (worse). Gate corr
  (pred, drift) = −0.40..−0.56; scale std(H·drift)/std(pred) = 0.6–0.74 (so A7 was
  a balanced combo, NOT a momentum artifact).
- **Root cause:** the phase2 Avellaneda–Lee residual subtracts the rolling OLS
  intercept (trailing drift) — factor_model.py `_rolling_ols_residual`. A reversion
  book is therefore structurally short drift, and residual accounting never charges
  for it. Tradeable hedged return = residual + drift; in this universe the two are
  near-perfect mirror images (reversion = −momentum on the same price moves), so
  Σw·(residual+drift) ≈ 0 for any w. The factor/beta replication is fine (≤0.8%/yr
  gap) — the wipeout was never a hedge bug.
- **Suggested fix:** (1) Execution permanently keeps dual-beta neutralization
  (correct risk control, ~15% alpha cost) + topk + drift_weight knob — all shipped.
  (2) Phase B retrain: drop the residual target; train the single MLP directly on
  the causally-hedged drift-inclusive return r − β·f so the net tradeable object is
  the objective, letting the net find non-linear joint structure a scalar λ cannot.
  (3) If a fresh MLP on r − β·f cannot beat zero → the alpha does not survive the
  hedge for this horizon/universe; change horizon or universe rather than tune.
- **Lesson / prevention:** validate signals in the accrual space they will be
  TRADED in, never only in the (circular) target space. A target that subtracts a
  causal, persistent component (drift/intercept) bakes in an unhedgeable position
  the backtest's residual P&L hides.
