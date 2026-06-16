# ETF Idiosyncratic Anomaly Detector

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/get-started/locally/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A **panel anomaly-detection system** over a universe of 97 ETFs. The model predicts the **magnitude of idiosyncratic deviation** (`|Residual|`) of each asset — the part of its move *not* explained by the market and dominant cross-asset factors — and is scored as a spatio-temporal anomaly detector, not by P&L.

The underlying prediction target is the **Avellaneda–Lee residual**: SPY removes the market factor; the top RMT-cleaned PCA eigenportfolios (selected by the Marchenko–Pastur bound) remove dominant cross-asset modes. What remains is the asset's idiosyncratic signal.

**Success criterion:** ROC-AUC lift over the naive trailing-volatility baseline (`lift > 0`).

---

## Research Timeline

| Phase | Direction | Outcome |
|:------|:----------|:--------|
| A1–A6 | Residual-reversion rank-IC → portfolio P&L | OOS Sharpe ~0.22 |
| A7b | λ-sweep: static `residual + λ·drift` combinations | No tradeable combination found ("valley of death") |
| **B (current)** | **Predict `\|Residual\|`; score as anomaly detector** | **Retrain in progress; baseline ROC-AUC gap being closed** |

The trading thesis is exhausted at this horizon/universe. The model is now a pure anomaly ranker.

---

## Architecture

### Identity vs. Context Decoupling

The model explicitly separates *who* an asset is from *what* it is currently doing:

- **Identity (Static DNA):** A 16-dimensional learnable embedding per asset. Lets the model cluster by sector, risk profile, and correlation peers without explicit labels.
- **Context (Dynamic State):** A dynamic representation from a 180-day rolling window of normalized returns and volatility, capturing the current market regime.

### Dual-Axis Transformer Backbone

```mermaid
graph TD
    subgraph Input_Layer
        R[Raw Returns] --Rolling Z-Score--> RN[Normalized Returns]
        R --Rolling Std--> S[Sigma / Volatility]
    end

    subgraph Backbone
        AE[Asset DNA Encoder] --> SA[Spatial Attention]
        SA --> TA[Temporal ALiBi Attention]
        TA --Query Tokens--> CA[Context Aggregator]
    end

    subgraph MoE_Head
        CA --Context Vector--> G[MoE Gate]
        S --Conditioning--> G
        G --Top-2 Routing--> E[Expert Ensemble]
        E --Normalized Preds--> RS[Rescaling Layer]
        S --Scale Factor--> RS
    end

    RS --> P[5-Day Residual Magnitude Forecast]
```

- **Spatial Attention:** Computes cross-asset correlations within each timeframe to reason about sector rotations and systemic moves.
- **Temporal ALiBi Attention:** Uses Attention with Linear Biases instead of positional encodings — enforces geometric recency bias, generalizes to variable window sizes.
- **MoE Gate:** Volatility-conditioned; routes to the top-2 experts most suited to the current regime. Experts are blind to raw `σ` and learn structural patterns; the gate handles scaling.

### Loss Function (Anomaly Config)

| Term | Weight | Role |
|:-----|:-------|:-----|
| `L_rank_ic` | 1.5 | Primary ranking objective |
| `L_hard` | 0.8 | Hard-example mining — top-magnitude anomalies only |
| `L_ccc` | 0.3 | Concordance correlation coefficient |
| `L_dist` | 0.1 | Distribution alignment |

With `abs_target=True`, `L_hard` mines only the top-magnitude events — no budget wasted on quiet assets.

---

## Technical Specifications

| Component | Value |
|:----------|:------|
| Model size | ~59K parameters |
| Input window | 180 trading days |
| Asset universe | 97 ETFs (5 sectors) |
| Forecast horizon | T+5 |
| Embargo | 5 days |
| Training | 5-fold walk-forward CV |

---

## Project Structure

```
src/
  phase3/       # Spatial + ALiBi temporal attention backbone
  phase4/       # MoE head (gating, experts, rescaling)
  phase5/       # Training engine, dataset, walk-forward CV
  phase6/       # Anomaly evaluation, inference, causal guard
    anomaly_eval.py    # Main evaluation entry point
    anomaly_metrics.py # ROC-AUC, PR-AUC, Precision@K, Regime-IC
    baseline.py        # Trailing-vol baseline for comparison
    causal_guard.py    # Leak detection
data/output/    # Sector parquets (pre-built, do not regenerate)
checkpoints/    # Trained model weights
```

---

## Running Evaluation

After GPU retrain completes (5-fold anomaly config):

```bash
# Score a sector parquet against the frozen checkpoint
python -m src.phase6.anomaly_eval --data data/output/Processed_Features_<sector>.parquet --infer

# Score using precomputed predictions
python -m src.phase6.anomaly_eval

# Override truth column
python -m src.phase6.anomaly_eval --truth-column Residual
```

Metrics reported: Precision@K (top/bottom hit rate), Regime-conditioned Rank-IC, Tail ROC-AUC, PR-AUC. No P&L, no Sharpe — those live in `phase6/main_backtest.py` for historical reproducibility only.

---

## Data

All 5 sector parquets are **pre-built** and carry causal `Residual`/`Residual_Sigma` + `Wavelet_HF_Norm` (16 feature columns). The anomaly `abs()` transform is applied in-dataset (`dataset.py` `abs_target` flag), never baked into the parquet.

**Do not regenerate parquets** — the causal construction is finalized.

---

> **Note:** This project is the result of an honest search for a tradeable edge in a noisy equity universe. The architecture is production-grade (59K params, walk-forward CV, causal guards), but the trading signal was not statistically robust enough to deploy. The anomaly-detection reframe tests whether the model has any residual predictive value in the absence of a P&L objective.
