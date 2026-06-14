# DATA.md — Input Data Scheme & Asset Universe

## Overview

The model operates on individual **equities** (not ETFs) organized into tight sector groups. Each group is its own independent universe. Assets within a group share a strong common factor, so after that factor is stripped out, what remains is each name's idiosyncratic deviation from its peers.

**Current objective — panel anomaly detection (Direction B, as of 2026-06-14).** The model no longer tries to trade the cross-section. The reversion-trading thesis is exhausted (the A7b λ-sweep proved no static residual+drift combination is tradeable at this horizon/universe). The model is now an **anomaly detector**: it predicts the *magnitude* of each name's idiosyncratic deviation — "which node is dislocating hard" — and is scored by ROC-AUC against a naive trailing-vol baseline, **not** by Sharpe. Concretely the training target is the absolute cumulative forward `Residual` (`target_column="Residual"`, `abs_target=True`), so the model learns deviation magnitude rather than direction.

---

## Asset Group Design Principles

Each group is built around four criteria:

**1. Sector coherence — all assets under one shared theme**
Every ticker in a group loads on the same underlying economic driver (e.g., all semiconductor names share the chip-cycle factor). This gives the model a genuine cross-section to rank rather than an arbitrary mix of unrelated names.

**2. High co-movement within the group**
Assets in a group tend to move together. The common sector factor dominates total variance. The model's signal exists precisely because of this co-movement: it finds which asset is stretched or compressed relative to its peers, not which sector is moving.

**3. Stationary idiosyncratic shocks**
After stripping the common sector factor, each asset's residual should behave like a stationary process. These residual deviations — names that have diverged from their sector — are the basis of the training target. Under the anomaly objective the target is the *magnitude* of the forward cumulative residual (its absolute value), so the model is rewarded for flagging which names are dislocating hardest, not for predicting the direction of any reversion.

**4. Broad enough to rank — 30 to 60 assets per sector**
A group needs enough members to produce a stable cross-sectional ranking. Too few assets (< ~15) gives noisy ranks with high variance; too many (> ~60) means the group starts spanning multiple distinct factors and coherence breaks down. The 30–60 range is the operational target.

---

## Current Sectors

Four sectors make up the universe, each as a CSV file under `data/input/sector_stocks/`. **Three are the trained universe** (semiconductors, regional banks, utilities); **grid & power is held out as the out-of-distribution (OOD) validation sector only** — it is scored after each epoch but never trained on, so it measures generalization to an unseen sector rather than contributing to the model. (Defense was dropped from the universe.)

### Semiconductors (`semiconductors.csv`) — ~35 assets — *trained*

The chip cycle is the common factor. Three sub-groups: **fabless** designers (NVDA, AMD, QCOM, AVGO, MRVL, ...), **equipment** makers (AMAT, ASML, LRCX, KLAC, ...), and **IDM/foundry** names (TSM, INTC, TXN, ADI, ON, NXPI, ...). SPY is included as the market factor anchor — used to strip broad equity beta before computing sector-relative signals.

### Regional Banks (`regional_banks.csv`) — ~59 assets — *trained*

The regional credit cycle and rate sensitivity are the common factors. Two sub-groups: **large-cap regionals** (USB, PNC, TFC, FITB, MTB, CFG, ...) and **high-liquidity mid/small caps** (EWBC, ZION, WAL, CMA, PNFP, ...). Large-caps anchor the factor; smaller names provide the cross-sectional spread.

### Utilities (`utilities.csv`) — ~30 assets — *trained*

The rate-sensitive regulated-utility cycle is the common factor. Sub-groups: **electric utilities** (NEE, SO, DUK, AEP, ETR, EXC, EIX, ...), **multi-utilities** (SRE, D, XEL, PEG, ED, WEC, DTE, ES, ...), **independent power producers** (VST, NRG, AES), plus **gas** (ATO) and **water** (AWK). SPY present as the market factor anchor.

### Grid & Power (`grid.csv`) — ~23 assets — *OOD validation only (not trained)*

The energy transition capex cycle is the common factor. Sub-groups: **construction services** (PWR, EME, MTZ, MYR), **electrical equipment** (ETN, AME, HUBB, ROP, OTIS, IR), **data center power** (VRT, CDRE), **power generation** (BW, CWEN, NEP, AES), and **solar** (FSLR, ENPH, SEDG, SPWR). Grid is wired into training as the `ood_data_path` — evaluated each epoch to gauge cross-sector generalization, but it does not influence early stopping or the learned weights.

---

## Raw Input: What Phase 1 Produces

Phase 1 fetches price history for all tickers in a given sector file and outputs a per-sector Parquet:

```text
data/output/Raw_Market_Data_<sector>.parquet
```

For example, running with `--sector semiconductors` produces `Raw_Market_Data_semiconductors.parquet`.

Each file is a **multi-index Parquet** with index `(Date, Ticker)` and four columns:

| Column      | Description                         |
|-------------|-------------------------------------|
| `Open`      | Opening price                       |
| `Close`     | Closing price                       |
| `Adj_Close` | Dividend/split-adjusted close price |
| `Volume`    | Daily traded volume                 |

All tickers within a sector share an **identical date index** aligned to NYSE business days. Missing data (names with later IPO dates) appears as `NaN` — not dropped — keeping the panel rectangular.

---

## Phase 1 Logic

Phase 1 is a **data ingestion pipeline only** — no feature engineering, no modelling. Its single responsibility is to reliably pull clean, aligned OHLCV data for a sector and gate on quality before anything downstream touches it.

**Invocation** — run with a sector name:

```bash
python -m src.phase1.main --sector semiconductors
```

The `--sector` flag is required. It sets the input CSV and auto-derives the output Parquet name.

The pipeline runs six stages in sequence:

**1. Load universe** — reads the sector CSV from `data/input/sector_stocks/<name>.csv`. Only the `ticker` column is required; other columns (company name, sub-sector, notes) are metadata.

**2. Check for existing data** — if a Parquet for this sector already exists, the pipeline switches to incremental mode: it fetches only the days after the last stored date and merges the new slice in.

**3. Fetch** — `DataFetcher` pulls adjusted OHLCV from Yahoo Finance for every ticker, using batch processing (10 tickers/batch) with exponential-backoff retry to survive rate limits.

**4. Align** — all tickers are reindexed to the same NYSE business-day calendar, enforcing the rectangular panel that downstream cross-sectional operations require.

**5. Validate** — `SanityChecker` runs four checks before writing:

- *Completeness*: all expected tickers were fetched
- *Structure*: all tickers share the identical date index
- *Value validity*: no zero or negative `Adj_Close`; no negative `Volume`
- *Coverage*: each ticker has at least 80% non-NaN days (handles recent IPOs)

**6. Persist** — `DataStorage` writes the validated multi-index DataFrame to Parquet (Snappy/PyArrow). In incremental mode it merges and deduplicates by index; in full-load mode it overwrites.

The output Parquet is the **only data source** for all downstream phases — nothing reads from Yahoo Finance again after this point.
