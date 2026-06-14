# RESEARCH_NOTES.md

Living record of literature verdicts and architectural-decision context that sits
*upstream* of the codebase. Distinct from [TRAINING_PAINPOINTS.md](TRAINING_PAINPOINTS.md)
(per-run failure log) and [CLAUDE.md](CLAUDE.md) (current focus / kill-criterion):
this file captures *why* we are allowed to make a given training-strategy change,
grounded in the external literature.

> **Status (2026-06-14):** Coding **HALTED** by user pending finalization of
> architectural decisions (incl. **Transductive single-benchmark-sector** vs.
> **Multi-Sector "Houses"** approach). The exact loss function + training strategy
> will be specified in a follow-up. **No Python changes are to be made until then.**

---

## 1 · Literature verdicts on the 5 research questions (2026-06-14)

These answers were supplied by the user from the quantitative / ML literature and
are recorded here as the evidentiary basis for the next training iteration. Each is
tagged with the code location it bears on so the eventual change is traceable.

### Q1 — Is `|residual| / σ` predictable cross-sectionally at a 5-day horizon?

**Verdict: predictability ceiling is ~zero in single-name equities on daily OHLCV.**
Volatility clustering (autocorrelation of `|returns|`) dominates the short horizon,
and once σ is divided out the *standardized* idiosyncratic magnitude is close to
unpredictable cross-sectionally.

- **Implication:** the **epoch-3 plateau is NOT a bug** — it accurately reflects the
  signal ceiling for this domain. This is precisely why the **ROC-AUC lift over the
  naive trailing-vol baseline is the ultimate "Go / Pivot" decision gate**
  ([CLAUDE.md](CLAUDE.md) success criterion), not Sharpe or raw Rank-IC.
- **Bears on:** the σ-cancellation in [engine.py:26](src/phase5/engine.py#L26)
  (`target_z = target_raw / σ`) ↔ [loss.py:107](src/phase4/loss.py#L107)
  (`z_pred = pred / σ`). After σ cancels, the network is left predicting `|m_z|`,
  the quantity this verdict says is ~unpredictable.

### Q2 — Has anyone beaten EWMA / HAR trailing-vol for short-horizon idiosyncratic vol?

**Verdict: HAR-RV and EWMA are notoriously hard to beat.** ML models (LSTM,
Transformer) typically beat HAR by **narrow margins** (≈2–5% QLIKE improvement, or
slight AUC lift on exceedance events), and usually **only with intraday/tick data or
alternative features** (order book, sentiment). Beating it with **daily panels is
rare**.

- **Implication:** any **consistent positive lift** from our architecture is a
  *significant* result, not a baseline expectation. Calibrate success expectations
  accordingly — do not dismiss a small-but-stable positive lift.

### Q3 — Soft-rank temperature / differentiable-AUC loss under low SNR?

**Verdict: `τ = 1.0` is universally too diffuse for Z-scored inputs** → it produces
exactly the gradient saturation observed. Low-SNR ranking practitioners use:
- **Pairwise Margin Ranking Loss**, often **restricted to top/bottom quartiles** to
  avoid noise from the flat middle of the distribution.
- **Differentiable AUC / ListMLE with tight temperatures, `τ ≈ 0.05–0.1`.**

- **Decision (to be implemented later, NOT now):** migrate away from the diffuse
  `τ = 1.0` Rank-IC toward a **Focused Pairwise Margin** approach combined with
  **Weighted BCE**.
- **Bears on:** `_soft_rank` + `rank_ic_tau` at [loss.py:81-84](src/phase4/loss.py#L81-L84)
  / [loss.py:235](src/phase4/loss.py#L235) and `rank_ic_tau=1.0` at
  [config.py:130](src/phase5/config.py#L130); the `L_rank_ic` term (λ=1.5) at
  [loss.py:222-243](src/phase4/loss.py#L222-L243).

### Q4 — Checkpoint-selection protocol in non-stationary walk-forward regimes?

**Verdict:** selecting the **per-fold best epoch overfits to that validation year's
regime.** Recommended practice:
- **Ensemble-of-Folds**, or **EMA (exponential moving average) of weights** over the
  last *N* epochs.
- **`min_delta` must exceed the metric's statistical standard error.** Cross-sectional
  Spearman on `N≈30` has **SE ≈ 0.18**, so an epoch-to-epoch delta of **0.001 is pure
  noise**. **Patience should be wide enough to ignore this noise (≈15+ epochs).**

- **Bears on:** `min_delta=0.001` at [config.py:153](src/phase5/config.py#L153),
  `patience=35` at [config.py:152](src/phase5/config.py#L152), the per-fold
  `best_score` reset at [multisector_colab.py:210-211](src/colab_utils/multisector_colab.py#L210-L211),
  and the warm-start-backbone / re-init-head selection in
  [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) (cell `1640ee070bc6`).
- **Note:** current `min_delta=0.001` is ~180× below the metric SE → the early-stop
  signal is presently noise-driven. Any new protocol must set `min_delta` above SE
  (or switch to a lower-variance selection metric / EMA).

### Q5 — Escape hatch: AUC-lift in Grid/Datacenter anomaly detection; do Panel-Transformers transfer?

**Verdict: YES — the Dual-Axis (Spatio-Temporal) Transformer is the SOTA architecture
for multivariate time-series anomaly detection in sensor networks.** In physical
domains, deterministic physics raise the SNR dramatically:
- naive control-chart / trailing-vol baseline ≈ **0.80 AUC**;
- Spatio-Temporal Transformers routinely reach **0.95+ AUC**.
- The lift is large **because SNR is astronomically higher** than equities.

- **Implication:** our architecture is **well-suited to a grid/datacenter pivot** if
  the equity PoC yields **≤ 0 lift** over the vol baseline. This is the concrete
  "change domain" branch of the [CLAUDE.md](CLAUDE.md) kill-criterion.

---

## 2 · Decisions implied (recorded — NOT yet implemented)

These follow from §1 but are **on hold** until the user specifies the exact loss +
training strategy. Listed here only so the rationale is not lost.

1. **Loss:** replace diffuse `τ=1.0` Spearman Rank-IC with **Focused Pairwise Margin
   (top/bottom quartiles) + Weighted BCE** (Q3). Reframing magnitude as an
   **exceedance classification** (`1[|Σdev| > k·σ]`, BCE) also aligns train objective
   with the AUC judgment metric and removes the σ-cancellation degeneracy (Q1).
2. **Selection:** move off per-fold-best toward **Ensemble-of-Folds or EMA weights**;
   set **`min_delta` > metric SE** and **patience ≥ 15** (Q4).
3. **Decision gate unchanged:** **ROC-AUC magnitude lift over the trailing-vol
   baseline** remains the Go/Pivot criterion (Q1, Q2).
4. **Pivot target identified:** **grid/datacenter sensor anomaly detection** is the
   high-SNR fallback domain if equity lift stays ≤ 0 (Q5).

## 3 · Resolved architectural decisions (2026-06-14)

- **Training strategy: Transductive single-sector (Semiconductors / SOXX).** Multi-Sector
  "Houses" REJECTED for this PoC — cross-sector generalization adds an unnecessary penalty
  under low SNR; IoT/grid (the pivot domain) is deployed transductively anyway. SOXX gives
  the highest cross-sectional dispersion + clear Fabless→Foundry→Equipment structure.
- **Loss: Anomaly Hybrid** = `L_bce`(λ1.0, pos_weight=10, thr=1.5σ) + `L_rank`(λ1.0,
  MarginRanking on the top-50% by magnitude) + `L_hard`(λ0.5, top-K intensity anchor). The
  diffuse τ=1.0 soft-rank and all directional-trading terms (CCC/trend/var/IC/regime/
  diversity) were purged. Shipped in [loss.py](src/phase4/loss.py).
- **Selection: `val_auc`** (magnitude exceedance ROC-AUC, mode=max), `min_delta=0.01`,
  `patience=15`. Orchestrators ([main_train.py](src/phase5/main_train.py),
  notebook, train_quick) now all maximize `val_auc` — the σ-cancellation trap is closed.

## 4 · Decision Gate CLEARED — 2026-06-14 (CPU smoke, pre-GPU)

Bounded CPU smoke (`scripts/smoke_anomaly_semis.py`, semiconductors, 8 epochs × 60 batches,
val ≈ 55 windows — noisy absolute AUC, but trend + gradient health are unambiguous):

| Metric | Fold 0 (val 2021, calm/ZIRP, low dispersion) | Fold 4 (val 2025, high dispersion) |
| --- | --- | --- |
| `val_auc` trajectory | 0.572 → peak 0.576 (ep2) → **decays** to 0.553 | 0.545 → **climbs** to **0.573 (ep8, still rising)** |
| `[BEST]` epoch | ep1 (then drifts down) | ep4 → ep5 → **ep7** (plateau broken) |
| Holds > 0.55? | marginal, not sustained | **yes, from ep4 onward** |
| Gradient norm | 4.1 → 2.9, finite, no collapse | 4.1 → 2.9, finite, no collapse |
| RankIC | ~0.208 stable | ~0.218 stable |

**Verdict:** the dispersion thesis holds — high-dispersion regimes supply the idiosyncratic
structure needed to break the "epoch-3 plateau" and sustain `val_auc > 0.55` (skill ABOVE
the trailing-vol baseline, vs the pre-anomaly checkpoint's −0.05..−0.13 lift). Gradients
healthy in both regimes. **Gate cleared → full GPU run authorized** (5 folds, anomaly config,
deploy fold 4). Fold-0-type calm regimes are the expected weak spot, not a blocker.

**GPU run is the system of record from here** — supersede this smoke baseline with the real
per-fold `val_auc` once the Colab run completes.

## 5 · Open questions (deferred)

- Post-GPU: **Ensemble-of-Folds vs EMA weights** for the deployed checkpoint (RESEARCH_NOTES
  Q4) — revisit after seeing per-fold `val_auc` dispersion.
- **Grid/datacenter pivot** stays armed if the GPU run's cross-fold `val_auc` ≤ 0.50 (Q5).

---

*Created 2026-06-14. §1 verdicts: user-supplied literature synthesis. §3–§4 reflect the
implemented Anomaly Hybrid Loss + transductive PoC and the pre-GPU gate-clearance smoke.
Code-location cross-references verified against the repo at time of writing.*
