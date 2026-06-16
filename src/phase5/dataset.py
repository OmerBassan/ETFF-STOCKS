"""
Phase 5: Time-Rigid Data Loader
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Sampler
from pathlib import Path
from typing import List, Dict, Optional


class ETFDataset(Dataset):
    """
    Time-series dataset for ETF / single-stock forecasting.

    Creates 180-day sliding windows with 5-day targets.
    Supports a fixed N_max tensor width so sector runs (dynamic constituent sets)
    can share a common embedding table: assets beyond the actual count are
    right-padded with zeros and exposed via `active_asset_mask`.
    """

    def __init__(self, data, window_size=180, forecast_horizon=5, n_max: int = None,
                 cumulative_target: bool = False, target_column: str = "Residual",
                 abs_target: bool = False, extra_feature_cols: tuple = ()):
        """
        Args:
            data: DataFrame with columns [Wavelet_*_Norm, Volume_Normalized,
                  Residual_Normalized, Hurst, Mask, Sigma, <target_column>,
                  <target_column>_Sigma]  MultiIndex: (Date, Ticker)
            window_size: Number of days for input (default 180)
            forecast_horizon: Number of days to predict (default 5)
            n_max: Fixed tensor width. When > len(tickers), all matrices are
                   right-padded with zeros so the output tensors always have shape
                   (..., n_max). `active_asset_mask` marks which slots are real.
                   When None, n_max = len(tickers) (no padding).
            target_column: prediction target column — "Residual" (legacy) or
                   "Hedged_Return" (Phase B drift-inclusive tradeable target). The
                   loss/rescale scale is read from "<target_column>_Sigma".
            abs_target: Direction-B ANOMALY objective. When True the (cumulative)
                   target is |Σ deviation| instead of the signed Σ deviation, so the
                   model is trained to predict DEVIATION MAGNITUDE (the standardized
                   surprise |m_z| after the engine's σ z-score), not direction. The
                   σ-rescaled output then = predicted forward |deviation| = the anomaly
                   score evaluated in phase6.anomaly_eval against the σ vol baseline.

        Two volatility scales are carried: raw `Sigma` feeds the MoE/HMM gate (regime
        signal, unused by the single-MLP head); `<target_column>_Sigma` z-scores the
        target in the loss and rescales the model output.
        """
        self.window_size = window_size
        self.forecast_horizon = forecast_horizon
        # When True, the target is the cumulative forward residual (sum t+1..t+H) and
        # the loss/rescale sigma is scaled by sqrt(H) so the z-score stays ~O(1).
        self.cumulative_target = cumulative_target
        # Anomaly objective: predict |deviation| magnitude rather than signed direction.
        self.abs_target = abs_target
        self._sigma_scale = float(np.sqrt(forecast_horizon)) if cumulative_target else 1.0

        # Pivot data to (Date, Ticker) format
        self.dates = data.index.get_level_values('Date').unique().sort_values()
        self.tickers = data.index.get_level_values('Ticker').unique().sort_values()
        self.n_assets = len(self.tickers)
        self.n_max = n_max if n_max is not None else self.n_assets
        if self.n_max < self.n_assets:
            raise ValueError(
                f"n_max ({self.n_max}) must be >= actual asset count ({self.n_assets})"
            )
        # Boolean mask: True for real assets, False for padding slots.
        self.active_asset_mask = np.zeros(self.n_max, dtype=bool)
        self.active_asset_mask[:self.n_assets] = True

        # Create matrices: (n_days, n_assets)
        self.returns_raw = data['Return'].unstack(fill_value=0).values  # kept for reference/PnL parity
        self.wavelet_trend = data['Wavelet_Trend_Norm'].unstack(fill_value=0).values
        self.wavelet_medium = data['Wavelet_Medium_Norm'].unstack(fill_value=0).values
        self.wavelet_short = data['Wavelet_Short_Norm'].unstack(fill_value=0).values
        # IMPROVEMENT_PLAN Step 2: cD1 high-frequency band as the 6th input channel.
        self.wavelet_hf = data['Wavelet_HF_Norm'].unstack(fill_value=0).values
        self.volume_norm = data['Volume_Normalized'].unstack(fill_value=0).values
        self.residual_norm = data['Residual_Normalized'].unstack(fill_value=0).values  # 5th input channel
        self.hurst = data['Hurst'].unstack(fill_value=0.5).values   # default: random walk
        # Optional extra input channels (e.g. HAR realized-vol HARv5/20/60_Norm) appended
        # after the 6 base channels. n_input_features must = 6 + len(extra_feature_cols).
        self.extra_feature_cols = tuple(extra_feature_cols)
        self.extra_features = [data[c].unstack(fill_value=0).fillna(0.0).values
                               for c in self.extra_feature_cols]
        self.mask = data['Mask'].unstack(fill_value=0).values
        self.sigma_gate = data['Sigma'].unstack(fill_value=0).values            # raw vol → gate
        # Target + its scale. The factor-model target carries genuine NaN during the
        # warm-up (first ~90d); fillna(0) gives the neutral z=0 label (fill_value only
        # fills inserted cells, not stored NaN — would NaN the loss). target_column
        # selects the prediction target: "Residual" (legacy) or "Hedged_Return" (Phase
        # B drift-inclusive tradeable target). Inputs are unchanged either way —
        # Residual_Normalized stays the 5th input channel above.
        self.target_column = target_column
        sigma_column = f"{target_column}_Sigma"
        self.residual_raw = data[target_column].unstack(fill_value=0).fillna(0.0).values       # target
        self.residual_sigma = data[sigma_column].unstack(fill_value=0).fillna(0.0).values  # loss/rescale scale

        # Calculate number of valid windows
        self.n_days = len(self.dates)
        self.n_windows = max(0, self.n_days - window_size - forecast_horizon + 1)
        
    def __len__(self):
        return self.n_windows
    
    def _pad_n(self, arr: np.ndarray, n_axis: int = -1) -> np.ndarray:
        """Right-pad the N axis of arr to n_max with zeros (no-op when n_max == n_assets).

        n_axis: which axis holds the asset (N) dimension. For most arrays N is the
        last axis (-1), but `features` is (T, N, 6) so its N axis is -2. Passing the
        wrong axis silently pads the channel dimension instead of N — the latent bug
        that only surfaces once n_max > n_assets (multi-sector padding).
        """
        if self.n_max == self.n_assets:
            return arr
        pad_width = [(0, 0)] * arr.ndim
        pad_width[n_axis] = (0, self.n_max - self.n_assets)
        return np.pad(arr, pad_width)

    def __getitem__(self, idx):
        """
        Get a single window.

        Returns:
            features:          (T, N_max, 6)
            mask:              (T, N_max)
            sigma_gate:        (N_max,)
            sigma_loss:        (N_max,)
            hurst:             (N_max,)
            targets:           (H, N_max)
            active_asset_mask: (N_max,) bool — True for real assets, False for padding
        """
        start_idx = idx
        end_idx = idx + self.window_size
        target_start = end_idx
        target_end = target_start + self.forecast_horizon

        trend_block  = self.wavelet_trend[start_idx:end_idx]
        medium_block = self.wavelet_medium[start_idx:end_idx]
        short_block  = self.wavelet_short[start_idx:end_idx]
        hf_block     = self.wavelet_hf[start_idx:end_idx]
        vol_block    = self.volume_norm[start_idx:end_idx]
        resid_block  = self.residual_norm[start_idx:end_idx]

        # 6 channels (IMPROVEMENT_PLAN Step 2): + Wavelet_HF_Norm (cD1) for 1-2d shocks.
        channels = [trend_block, medium_block, short_block, hf_block, vol_block, resid_block]
        # Optional extra channels (HAR realized-vol) sliced to the same window.
        for arr in self.extra_features:
            channels.append(arr[start_idx:end_idx])
        features = np.stack(channels, axis=-1)

        mask       = self.mask[start_idx:end_idx]
        sigma_gate = self.sigma_gate[end_idx - 1]
        sigma_loss = self.residual_sigma[end_idx - 1]
        hurst      = self.hurst[end_idx - 1]
        targets    = self.residual_raw[target_start:target_end]

        # HORIZON PIVOT: cumulative forward residual = the P&L of an H-day hold.
        # Scale sigma by sqrt(H) so target/sigma stays ~O(1) (the loss z-scores by
        # sigma and clips ±5; an unscaled H-day cumulative would saturate). The model
        # output is rescaled by this same sigma, so train/serve stay consistent.
        if self.cumulative_target:
            targets = np.cumsum(targets, axis=0)
            sigma_loss = sigma_loss * self._sigma_scale

        # Anomaly objective: magnitude target. After the engine z-scores by sigma_loss
        # (=σ·√H), targets[:, -1] = |Σ dev| becomes |m_z| (standardized surprise), so the
        # head learns deviation MAGNITUDE. Applied after cumsum so the scored slot [-1]
        # is the abs of the full H-day cumulative; only [-1] is read downstream.
        if self.abs_target:
            targets = np.abs(targets)

        # Pad N axis to n_max (no-op when n_max == n_assets).
        # features is (T, N, 6) → N is axis -2; all others have N as the last axis.
        features   = self._pad_n(features, n_axis=-2)  # (T, N_max, 6)
        mask       = self._pad_n(mask)       # (T, N_max)
        sigma_gate = self._pad_n(sigma_gate) # (N_max,)
        sigma_loss = self._pad_n(sigma_loss) # (N_max,)
        hurst      = self._pad_n(hurst)      # (N_max,)
        targets    = self._pad_n(targets)    # (H, N_max)

        return (
            torch.FloatTensor(features),
            torch.FloatTensor(mask),
            torch.FloatTensor(sigma_gate),
            torch.FloatTensor(sigma_loss),
            torch.FloatTensor(hurst),
            torch.FloatTensor(targets),
            torch.BoolTensor(self.active_asset_mask),  # (N_max,) — same for every window
        )


class WalkForwardSplitter:
    """
    Creates time-based train/val splits for walk-forward validation
    """
    
    def __init__(self, fold_configs, window_size: int = 180, forecast_horizon: int = 5,
                 cumulative_target: bool = False, target_column: str = "Residual",
                 abs_target: bool = False):
        """
        Args:
            fold_configs: List of dicts with train_start, train_end, val_start, val_end
            window_size / forecast_horizon / cumulative_target: passed to ETFDataset so
                the dataset geometry matches the training config (previously hardcoded).
            target_column: prediction target column ("Residual" | "Hedged_Return").
            abs_target: Direction-B anomaly objective — predict |deviation| magnitude.
        """
        self.fold_configs = fold_configs
        self.window_size = window_size
        self.forecast_horizon = forecast_horizon
        self.cumulative_target = cumulative_target
        self.target_column = target_column
        self.abs_target = abs_target

    def _make_dataset(self, data):
        return ETFDataset(data, window_size=self.window_size,
                          forecast_horizon=self.forecast_horizon,
                          cumulative_target=self.cumulative_target,
                          target_column=self.target_column,
                          abs_target=self.abs_target)

    def create_folds(self, data_path):
        """
        Create train/val datasets for each fold

        Args:
            data_path: Path to Processed_Features.parquet

        Returns:
            List of (train_dataset, val_dataset) tuples
        """
        # Load full data
        data = pd.read_parquet(data_path)

        folds = []
        for config in self.fold_configs:
            train_data = data[
                (data.index.get_level_values('Date') >= config['train_start']) &
                (data.index.get_level_values('Date') <= config['train_end'])
            ]
            val_data = data[
                (data.index.get_level_values('Date') >= config['val_start']) &
                (data.index.get_level_values('Date') <= config['val_end'])
            ]
            folds.append((self._make_dataset(train_data), self._make_dataset(val_data)))

        return folds


class PurgedWalkForwardSplitter(WalkForwardSplitter):
    """
    Walk-forward splitter with an explicit purge/embargo gap (Lopez de Prado).

    The plain WalkForwardSplitter places train and validation on adjacent date
    ranges (train_end = val_start - 1 day). With 180-day input windows and 5-day
    targets, samples straddling that boundary can share information, inflating
    validation metrics. This splitter pulls `embargo_days` trading days off the END
    of each training range so a clean temporal buffer separates train from val.

    Default embargo = forecast horizon (the target span), the minimum needed so no
    training target overlaps the validation window.
    """

    def __init__(self, fold_configs, embargo_days: int = 5, window_size: int = 180,
                 forecast_horizon: int = 5, cumulative_target: bool = False,
                 target_column: str = "Residual", abs_target: bool = False):
        super().__init__(fold_configs, window_size=window_size,
                         forecast_horizon=forecast_horizon, cumulative_target=cumulative_target,
                         target_column=target_column, abs_target=abs_target)
        self.embargo_days = embargo_days

    def create_folds(self, data_path):
        data = pd.read_parquet(data_path)
        all_dates = data.index.get_level_values('Date').unique().sort_values()

        folds = []
        for config in self.fold_configs:
            train_start = pd.Timestamp(config['train_start'])
            val_start = pd.Timestamp(config['val_start'])

            # Purge: the last valid training date is `embargo_days` trading days
            # BEFORE val_start, regardless of the configured train_end.
            prior = all_dates[all_dates < val_start]
            if len(prior) > self.embargo_days:
                purged_train_end = prior[-(self.embargo_days + 1)]
            else:
                purged_train_end = pd.Timestamp(config['train_end'])
            effective_train_end = min(pd.Timestamp(config['train_end']), purged_train_end)

            dates = data.index.get_level_values('Date')
            train_data = data[(dates >= train_start) & (dates <= effective_train_end)]
            val_data = data[(dates >= val_start) &
                            (dates <= pd.Timestamp(config['val_end']))]

            folds.append((self._make_dataset(train_data), self._make_dataset(val_data)))

        return folds


def create_dataloader(dataset, batch_size=16, shuffle=False, num_workers=0,
                      n_max: int = None):
    """
    Create DataLoader with strict time-series settings

    Args:
        dataset: ETFDataset instance
        batch_size: Batch size (default 16)
        shuffle: MUST be False for time-series (default False)
        num_workers: Number of workers (default 0 for Windows compatibility)

    Returns:
        DataLoader
    """
    if shuffle:
        raise ValueError("shuffle=True violates time-series integrity! Must be False.")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # CRITICAL: No shuffling
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )


class SequentialBootstrapSampler:
    """
    Sequential-bootstrap ordering over a single sector's windows (Lopez de Prado,
    Advances in Financial ML §4.5), per IMPROVEMENT_PLAN Step 2 (05_information_leakage.md).

    Why: window i predicts the H-day forward residual on target days [i+W, i+W+H-1], so
    two windows i, j share max(0, H - |i - j|) of their H target days. Uniform random
    batching (torch.randperm) lets a single macro move reappear — near-duplicated — many
    times inside one batch, multiplying its gradient and breeding overconfidence.

    This sampler instead draws the within-sector order one index at a time, with the
    probability of the next draw ∝ 1 / (1 + accumulated target overlap) against the
    indices already drawn this epoch. Overlapping windows are pushed apart in the
    ordering, so the fixed-size chunks SectorStratifiedSampler slices into batches hold
    decorrelated labels. Drawn WITHOUT replacement → still a full permutation (every
    window appears exactly once per epoch), so batch counts are unchanged.
    """

    def __init__(self, count: int, forecast_horizon: int = 5):
        self.count = int(count)
        self.horizon = max(1, int(forecast_horizon))

    def ordering(self, generator: torch.Generator) -> List[int]:
        """Return a length-`count` permutation of local indices, sequential-bootstrap order."""
        n = self.count
        if n <= 1:
            return list(range(n))
        H = self.horizon
        acc = torch.zeros(n, dtype=torch.float64)          # accumulated target overlap
        available = torch.ones(n, dtype=torch.bool)
        zero = torch.zeros(1, dtype=torch.float64)
        order: List[int] = []
        for _ in range(n):
            # Inverse-overlap draw weight; masked-out (already drawn) indices get 0.
            weights = torch.where(available, 1.0 / (1.0 + acc), zero)
            idx = int(torch.multinomial(weights, 1, generator=generator).item())
            order.append(idx)
            available[idx] = False
            # Accumulate the shared-target-day count onto every window within H-1 of idx.
            lo = max(0, idx - H + 1)
            hi = min(n, idx + H)                           # exclusive
            pos = torch.arange(lo, hi)
            acc[lo:hi] += (H - (pos - idx).abs()).to(acc.dtype)
        return order


class SectorStratifiedSampler(Sampler):
    """
    Batch sampler that guarantees every batch is 100% from a single sector.

    This is a BATCH sampler: __iter__ yields lists of indices (one list per batch),
    used via DataLoader(batch_sampler=...). Batches are built by chunking each
    sector's index list independently, so a batch can NEVER span a sector boundary
    — regardless of whether the sector's window count divides evenly by batch_size.

    A naive index-stream sampler + drop_last would leak across boundaries whenever a
    sector size is not a multiple of batch_size (drop_last only drops the final
    partial batch of the whole stream, not the partial batch at each sector
    transition). Chunking per-sector is the robust fix.

    Within each sector, indices are shuffled; the order in which sectors' batches are
    emitted is also shuffled (or sequential) to vary gradient diversity per epoch.
    """

    def __init__(self, dataset: ConcatDataset, batch_size: int = 16,
                 shuffle: bool = True, seed: int = 42, drop_last: bool = True,
                 sequential_bootstrap: bool = False, forecast_horizon: int = 5):
        """
        Args:
            dataset: torch.utils.data.ConcatDataset combining multiple ETFDataset instances
            batch_size: Number of samples per batch
            shuffle: Whether to shuffle within-sector indices and batch order (default True)
            seed: Random seed for reproducibility
            drop_last: Drop each sector's trailing partial batch (default True). When
                       False, a sector contributes a final pure batch of < batch_size.
            sequential_bootstrap: When True (and shuffle), the within-sector order is drawn
                       by SequentialBootstrapSampler (inverse target-overlap weighting) instead
                       of a uniform torch.randperm — IMPROVEMENT_PLAN Step 2. No-op when
                       shuffle is False (validation keeps sequential order).
            forecast_horizon: Target span H used to compute window overlap for the bootstrap.
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.sequential_bootstrap = sequential_bootstrap
        self.forecast_horizon = forecast_horizon
        self.epoch = 0

        # Pre-compute sector index ranges from cumulative_sizes
        cumsum = self.dataset.cumulative_sizes
        self.sector_ranges = []
        start = 0
        for cumsum_end in cumsum:
            self.sector_ranges.append((start, cumsum_end))
            start = cumsum_end
        self.n_sectors = len(self.dataset.datasets)

    def set_epoch(self, epoch: int):
        """
        Called from training loop to ensure deterministic per-epoch shuffling.

        Args:
            epoch: Current epoch number
        """
        self.epoch = epoch

    def _build_batches(self):
        """Build the list of pure-sector batches (each batch is a list of global indices)."""
        rng = torch.Generator()
        rng.manual_seed(self.seed + self.epoch)

        all_batches = []
        for start, end in self.sector_ranges:
            count = end - start
            if self.shuffle:
                if self.sequential_bootstrap:
                    # Inverse target-overlap ordering (decorrelates overlapping labels).
                    perm = SequentialBootstrapSampler(
                        count, self.forecast_horizon).ordering(rng)
                else:
                    perm = torch.randperm(count, generator=rng).tolist()
            else:
                perm = list(range(count))
            global_idx = [start + i for i in perm]

            # Chunk WITHIN this sector → batches can never cross a boundary
            for b in range(0, count, self.batch_size):
                batch = global_idx[b:b + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                all_batches.append(batch)

        # Shuffle the ORDER of batches (each batch stays pure)
        if self.shuffle:
            order = torch.randperm(len(all_batches), generator=rng).tolist()
            all_batches = [all_batches[i] for i in order]

        return all_batches

    def __iter__(self):
        """Yield one list of indices per batch (each batch is single-sector)."""
        for batch in self._build_batches():
            yield batch

    def __len__(self):
        """Number of batches (depends on drop_last and per-sector sizes)."""
        n = 0
        for start, end in self.sector_ranges:
            count = end - start
            if self.drop_last:
                n += count // self.batch_size
            else:
                n += (count + self.batch_size - 1) // self.batch_size
        return n


def create_multisector_dataloader(
    dataset: ConcatDataset,
    sampler: SectorStratifiedSampler,
    num_workers: int = 0,
) -> DataLoader:
    """
    Create DataLoader for multi-sector training with sector-stratified batching.

    The sampler is a BATCH sampler (yields lists of indices), so it is passed via
    batch_sampler=. batch_size / shuffle / drop_last are owned by the sampler and
    must NOT be passed to the DataLoader (PyTorch forbids combining them with
    batch_sampler).

    Args:
        dataset: ConcatDataset combining sector ETFDataset instances
        sampler: SectorStratifiedSampler instance (batch sampler)
        num_workers: Number of workers (default 0)

    Returns:
        DataLoader that emits single-sector batches.
    """
    return DataLoader(
        dataset,
        batch_sampler=sampler,  # batch sampler enforces single-sector batches
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
    )


class MultiSectorPurgedWalkForwardSplitter:
    """
    Aligned walk-forward splitter for multi-sector training.

    Creates synchronized train/val folds across multiple sectors using shared
    date boundaries. Each sector's windows are independently purged with
    embargo_days, then combined into a ConcatDataset. Optionally creates an OOD
    validation dataset (e.g., defense sector) that is not used for training.
    """

    def __init__(
        self,
        fold_configs: List[Dict],
        sector_data_paths: Dict[str, str],
        n_max: int,
        ood_data_path: Optional[str] = None,
        embargo_days: int = 5,
        window_size: int = 180,
        forecast_horizon: int = 5,
        cumulative_target: bool = False,
        target_column: str = "Residual",
        abs_target: bool = False,
    ):
        """
        Args:
            fold_configs: List of dicts with train_start, train_end, val_start, val_end
            sector_data_paths: Dict mapping sector_name → parquet_path for training sectors
            n_max: Global tensor width (padding size) — must be >= largest sector size
            ood_data_path: Optional path to OOD parquet (e.g., defense) for validation only
            embargo_days: Trading days to purge from end of train window (default 5)
            window_size / forecast_horizon / cumulative_target: ETFDataset geometry —
                must match the training config (the horizon pivot needs these threaded).
            target_column: prediction target column passed to ETFDataset ("Residual"
                legacy or "Hedged_Return" Phase B).
            abs_target: Direction-B anomaly objective — predict |deviation| magnitude.
        """
        self.fold_configs = fold_configs
        self.sector_data_paths = sector_data_paths
        self.n_max = n_max
        self.ood_data_path = ood_data_path
        self.embargo_days = embargo_days
        self.window_size = window_size
        self.forecast_horizon = forecast_horizon
        self.cumulative_target = cumulative_target
        self.target_column = target_column
        self.abs_target = abs_target

    def _make_dataset(self, data):
        return ETFDataset(data, window_size=self.window_size,
                          forecast_horizon=self.forecast_horizon,
                          n_max=self.n_max, cumulative_target=self.cumulative_target,
                          target_column=self.target_column,
                          abs_target=self.abs_target)

    @staticmethod
    def _compute_purged_train_end(all_dates, val_start, embargo_days):
        """
        Compute the purged training end date given a validation start.

        Args:
            all_dates: Sorted array of all available dates
            val_start: Validation start date (Timestamp)
            embargo_days: Number of trading days to embargo before val_start

        Returns:
            Purged training end date (Timestamp)
        """
        prior = all_dates[all_dates < val_start]
        if len(prior) > embargo_days:
            return prior[-(embargo_days + 1)]
        else:
            return prior[-1] if len(prior) > 0 else val_start

    def create_folds(self) -> List[Dict]:
        """
        Create aligned folds across all training sectors + OOD dataset.

        Returns:
            List of dicts, one per fold:
            {
                "train_dataset": ConcatDataset of training sectors,
                "val_dataset": ConcatDataset of training sectors,
                "ood_dataset": ETFDataset or None,
                "sector_names": List of sector names in ConcatDataset order,
            }
        """
        folds = []

        for fold_config in self.fold_configs:
            train_datasets = []
            val_datasets = []
            sector_names = []

            # Process each training sector
            for sector_name, data_path in self.sector_data_paths.items():
                # Load sector data
                data = pd.read_parquet(data_path)
                all_dates = data.index.get_level_values('Date').unique().sort_values()

                # Compute purged train end
                train_start = pd.Timestamp(fold_config['train_start'])
                val_start = pd.Timestamp(fold_config['val_start'])
                val_end = pd.Timestamp(fold_config['val_end'])

                purged_train_end = self._compute_purged_train_end(
                    all_dates, val_start, self.embargo_days
                )
                effective_train_end = min(pd.Timestamp(fold_config['train_end']), purged_train_end)

                # Filter data
                dates = data.index.get_level_values('Date')
                train_data = data[(dates >= train_start) & (dates <= effective_train_end)]
                val_data = data[(dates >= val_start) & (dates <= val_end)]

                # Create padded datasets (geometry from config: window/horizon/cumulative)
                train_datasets.append(self._make_dataset(train_data))
                val_datasets.append(self._make_dataset(val_data))
                sector_names.append(sector_name)

            # Create OOD dataset if path provided
            ood_dataset = None
            if self.ood_data_path:
                ood_data = pd.read_parquet(self.ood_data_path)
                dates = ood_data.index.get_level_values('Date')
                val_start = pd.Timestamp(fold_config['val_start'])
                val_end = pd.Timestamp(fold_config['val_end'])
                ood_val_data = ood_data[(dates >= val_start) & (dates <= val_end)]
                ood_dataset = self._make_dataset(ood_val_data)

            folds.append({
                "train_dataset": ConcatDataset(train_datasets),
                "val_dataset": ConcatDataset(val_datasets),
                "ood_dataset": ood_dataset,
                "sector_names": sector_names,
            })

        return folds
