# Generative ETF Forecaster: Regime-Aware MoE Transformer

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/get-started/locally/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A high-performance, modular **spread-residual statistical-arbitrage** engine over a universe of 97 ETFs. Rather than forecasting raw returns, the model predicts the **T+1 / T+5 factor residual** of each asset — the part of its move *not* explained by the market and the dominant cross-asset risk factors — and trades the reversion/continuation of >2σ residual dislocations. This makes the book **market-neutral by construction** (|Beta| ≈ 0). The system leverages a **Regime-Aware Mixture-of-Experts (MoE) Transformer**, optimized for the low signal-to-noise environment of financial markets.

> **Note:** the prediction target is the **factor residual** from **SPY + RMT-cleaned PCA eigenportfolios** of the whole universe (Avellaneda–Lee residual reversion): SPY removes the market, then the top eigenportfolios — selected by the Marchenko–Pastur bound — remove the dominant cross-asset modes (signed, non-equal weights that capture sector rotation *and* anti-correlation). Selectable via `factor_method` (`eigen` default; `asset_class` / `market` for ablation). See [`PLAN.md`](PLAN.md) for the full refactor. The Spatio-Temporal + MoE backbone below is unchanged; only the predicted quantity and the shock definition moved into residual space.

---

## 🏗️ Architectural Philosophy: Identity vs. Context

Most financial models suffer from "feature entanglement," where the model fails to distinguish between *who* an asset is (its fundamental DNA) and *what* it is doing (its current market behavior). Our architecture explicitly decouples these two dimensions:

1.  **Identity (Static DNA)**: A 16-dimensional learnable embedding space for each asset. This allows the model to cluster assets by sector, risk profile, and correlation peers (e.g., Tech ↔ Tech, Energy ↔ Energy) without explicit labels.
2.  **Context (Dynamic State)**: A dynamic representation generated from a 180-day rolling window of normalized returns and volatility, capturing the current market regime.

---

## 🚀 Key Innovations

### 1. Dual-Axis Transformer Backbone
Instead of a standard temporal transformer, we employ a **Spatial-Temporal Attention** mechanism:
-   **Spatial Attention**: Computes cross-asset correlations within each timeframe, allowing the model to "reason" about sector rotations and systemic market moves.
-   **Temporal ALiBi Attention**: Uses **Attention with Linear Biases (ALiBi)** instead of traditional positional encodings. This enforces a geometric recency bias, ensuring the model prioritizes the most recent market data while maintaining $O(1)$ generalization to variable window sizes.

### 2. Regime-Aware MoE Engine
The prediction head isn't a single MLP, but a **Mixture-of-Experts (MoE)** system:
-   **Volatility-Conditioned Gating**: A specialized "Gate" network receives both the market context and the local volatility ($\sigma$). It routes the data to the top-2 experts most suited for the current regime (e.g., a "Trending Expert" for low-volatility or a "Reversal Expert" for high-volatility).
-   **Expert Blindness**: Experts are intentionally "blind" to raw volatility ($\sigma$) and only see the normalized context. This forces experts to learn structural patterns, while the Gate handles the scaling and regime selection.

### 3. Momentum Mining Loss
We utilize a multi-component loss function designed to maximize "Alpha" rather than just minimizing MSE:
-   **Hard Example Mining**: Weights the top 10% most difficult predictions higher.
-   **Winner/Loser Asymmetry**: High-priority weighting for assets experiencing extreme momentum, ensuring the model captures major breakout opportunities and avoids catastrophic drops.
-   **Expert Orthogonality**: A penalty term that forces experts to specialize in different market conditions, preventing mode collapse.

---

## 📊 Technical Specifications

```mermaid
graph TD
    subgraph Input_Layer
        R[Raw Returns] --Rolling Z-Score--> RN[Normalized Returns]
        R --Rolling Std--> S[Sigma / Volatility]
    end

    subgraph Backbone_Phase_3
        AE[Asset DNA Encoder] --> SA[Spatial Attention]
        SA --> TA[Temporal ALiBi Attention]
        TA --Query Tokens--> CA[Context Aggregator]
    end

    subgraph MoE_Engine_Phase_4
        CA --Context Vector--> G[MoE Gate]
        S --Conditioning--> G
        G --Top-2 Routing--> E[Expert Ensemble]
        E --Normalized Preds--> RS[Rescaling Layer]
        S --Scale Factor--> RS
    end

    RS --> P[5-Day Forecast]
```

| Component | Specification | Innovation |
| :--- | :--- | :--- |
| **Model Size** | ~59K Parameters | High efficiency, low risk of overfitting |
| **Input Window** | 180 Trading Days | Multi-scale temporal awareness |
| **Asset Universe** | 97 ETFs | Scalable cross-asset reasoning |
| **Prediction Horizon**| T+1 to T+5 | Multi-step forecasting anchors |
| **Gating Logic** | Top-2 Soft Gating | Smooth transitions between regimes |

---

## 🛠️ Performance & Optimization
-   **Recursive Incremental Pipeline**: Automatically updates the 10-year training corpus via Yahoo Finance API, ensuring the model never trains on "stale" regimes.
-   **Memory-Efficient I/O**: Utilizes **Parquet** serialization with Snappy compression for 10x faster feature loading compared to CSV.
-   **Z-Score Normalization**: Implements `NaN`-aware rolling normalization to handle asset delistings or data gaps gracefully.

---

## 🔮 Future Roadmap: Project Chimera
We are currently developing a **Universal Asset Encoder**, transitioning the model from a **Transductive** (fixed-universe) to an **Inductive** (open-universe) architecture:
-   **Zero-Shot Inference**: Capability to predict returns for any ticker (Crypto, International, Private Assets) without retraining.
-   **Inducing Point Attention**: Scaling spatial reasoning to 10,000+ assets using learned market tokens ($O(N \cdot K)$ complexity).
-   **Multi-Modal DNA**: Integrating AUM, Expense Ratios, and Sector Metadata into the identity generation process.

---

> [!IMPORTANT]
> This project is designed for institutional-grade architectural complexity while maintaining a lightweight parameter count (59K), proving that "Smart" design beats "Large" scale in noisy financial domains.
