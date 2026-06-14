"""
Drive-Based Dataset for Colab
Loads from Drive with caching support
"""

import torch
import pandas as pd
from torch.utils.data import Dataset


class DriveETFDataset(Dataset):
    """
    ETF Dataset that loads from Drive with incremental processing
    Uses cached tensors if available
    """
    
    def __init__(self, drive_manager, fold_config, is_train=True, 
                 window_size=180, forecast_horizon=5, use_cache=True):
        self.drive = drive_manager
        self.window_size = window_size
        self.forecast_horizon = forecast_horizon
        
        # Check for cached tensors. The cache key encodes the actual date range so a
        # purged/embargoed train_end (Phase-0) gets its OWN cache file and never
        # collides with a stale un-purged cache (which is keyed only by fold/split).
        fold_idx = fold_config['fold_idx']
        split = 'train' if is_train else 'val'
        _start = fold_config['train_start'] if is_train else fold_config['val_start']
        _end = fold_config['train_end'] if is_train else fold_config['val_end']
        cache_key = f"fold{fold_idx}_{split}_{_start}_{_end}"
        cache_path = self.drive.get_path(f"cache/processed_tensors/{cache_key}.pt")
        
        if use_cache and cache_path.exists():
            print(f"✓ Loading cached tensors from Drive: {cache_key}")
            cached = torch.load(cache_path, weights_only=False)
            self.returns = cached['returns']
            self.volume = cached.get('volume', None)
            self.wavelet_trend = cached.get('wavelet_trend', None)
            self.wavelet_medium = cached.get('wavelet_medium', None)
            self.wavelet_short = cached.get('wavelet_short', None)
            self.hurst = cached.get('hurst', None)
            self.mask = cached['mask']
            self.sigma = cached['sigma']
            # Residual-target fields (PLAN.md §3 Option 1); absent in pre-refactor caches.
            self.residual_norm = cached.get('residual_norm', None)   # 5th input channel
            self.residual_sigma = cached.get('residual_sigma', None) # loss/rescale scale
            self.target = cached.get('target', None)                 # Residual_Normalized targets
            self.n_windows = cached['n_windows']
            self.n_assets = cached['n_assets']

            # Re-process if cache is missing any new fields
            missing = any(f is None for f in [
                self.volume, self.wavelet_trend, self.wavelet_medium,
                self.wavelet_short, self.hurst,
                self.residual_norm, self.residual_sigma, self.target,
            ])
            if missing:
                print("⚠️  Cache outdated (missing wavelet/hurst fields). Re-processing...")
                self._process_from_parquet(fold_config, is_train)
                if use_cache:
                    self._save_cache(cache_path)
        else:
            print(f"Processing data from parquet (will cache to Drive)...")
            self._process_from_parquet(fold_config, is_train)
            
            # Save cache to Drive
            if use_cache:
                self._save_cache(cache_path)
    
    def _process_from_parquet(self, fold_config, is_train):
        """Load and process from parquet file"""
        # Load parquet from Drive
        parquet_path = self.drive.get_path("data/output/Processed_Features.parquet")
        data = pd.read_parquet(parquet_path)
        
        # Filter by date range
        if is_train:
            start_date = fold_config['train_start']
            end_date = fold_config['train_end']
        else:
            start_date = fold_config['val_start']
            end_date = fold_config['val_end']
        
        data = data[
            (data.index.get_level_values('Date') >= start_date) &
            (data.index.get_level_values('Date') <= end_date)
        ]
        
        # Pivot to matrices
        self.returns = data['Return_Normalized'].unstack(fill_value=0).values   # kept for reference
        self.volume = data['Volume_Normalized'].unstack(fill_value=0).values
        self.wavelet_trend = data['Wavelet_Trend_Norm'].unstack(fill_value=0).values
        self.wavelet_medium = data['Wavelet_Medium_Norm'].unstack(fill_value=0).values
        self.wavelet_short = data['Wavelet_Short_Norm'].unstack(fill_value=0).values
        self.hurst = data['Hurst'].unstack(fill_value=0.5).values
        self.mask = data['Mask'].unstack(fill_value=0).values
        self.sigma = data['Sigma'].unstack(fill_value=0).values                  # raw vol → gate
        # Residual targets (PLAN.md §3 Option 1): predict future residuals.
        # Targets are the already-z-scored Residual_Normalized (this trainer feeds
        # z-score targets straight to the loss); residual sigma rescales the output.
        self.residual_norm = data['Residual_Normalized'].unstack(fill_value=0).fillna(0.0).values  # 5th channel + target
        self.residual_sigma = data['Residual_Sigma'].unstack(fill_value=0).fillna(0.0).values      # loss/rescale scale
        self.target = self.residual_norm

        # Handle missing data cleanly
        # If an asset has no price history in a window, its sigma is NaN/0.
        # Falling back to 1e-6 creates microscopic targets that explode gradients during Z-score denormalization.
        # INSTEAD: We fall back to 1.0 (neutral scaling) and force the mask to 0.0 so the model ignores it.
        import numpy as np

        # Identify missing/invalid sigma (either the gate sigma or the residual sigma).
        invalid_gate = np.isnan(self.sigma) | np.isinf(self.sigma) | (np.abs(self.sigma) < 1e-6)
        invalid_resid = np.isnan(self.residual_sigma) | np.isinf(self.residual_sigma) | (np.abs(self.residual_sigma) < 1e-6)

        # 1. Fallback to 1.0 (neutral scaling) so normalized * 1.0 = normalized
        self.sigma = np.where(invalid_gate, 1.0, self.sigma)
        self.residual_sigma = np.where(invalid_resid, 1.0, self.residual_sigma)

        # 2. Force mask to 0 for these windows so they don't affect attention/loss
        self.mask = np.where(invalid_gate | invalid_resid, 0.0, self.mask)

        self.n_assets = self.returns.shape[1]
        self.n_windows = max(0, len(self.returns) - self.window_size - self.forecast_horizon + 1)
        
        print(f"  Processed: {len(self.returns)} days, {self.n_assets} assets, {self.n_windows} windows")
    
    def _save_cache(self, cache_path):
        """Save processed tensors to Drive"""
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'returns': self.returns,
            'volume': self.volume,
            'wavelet_trend': self.wavelet_trend,
            'wavelet_medium': self.wavelet_medium,
            'wavelet_short': self.wavelet_short,
            'hurst': self.hurst,
            'mask': self.mask,
            'sigma': self.sigma,
            'residual_norm': self.residual_norm,
            'residual_sigma': self.residual_sigma,
            'target': self.target,
            'n_windows': self.n_windows,
            'n_assets': self.n_assets
        }, cache_path)
        print(f"✓ Cached tensors saved to Drive")
    
    def __len__(self):
        return self.n_windows
    
    def __getitem__(self, idx):
        import numpy as np
        start_idx = idx
        end_idx = idx + self.window_size
        target_start = end_idx

        # 5-channel features: [Wavelet_Trend, Wavelet_Medium, Wavelet_Short, Volume,
        # Residual_Normalized] → (T, N, 5)
        features = np.stack([
            self.wavelet_trend[start_idx:end_idx],
            self.wavelet_medium[start_idx:end_idx],
            self.wavelet_short[start_idx:end_idx],
            self.volume[start_idx:end_idx],
            self.residual_norm[start_idx:end_idx],
        ], axis=-1)

        features = torch.FloatTensor(features)
        mask = torch.FloatTensor(self.mask[start_idx:end_idx])
        sigma_gate = torch.FloatTensor(self.sigma[end_idx - 1])           # raw vol → gate
        sigma_loss = torch.FloatTensor(self.residual_sigma[end_idx - 1])  # residual vol → loss/rescale
        hurst = torch.FloatTensor(self.hurst[end_idx - 1])        # (N,)

        # Vector Trend: Day 1 and Day 5 residual targets (already z-scored).
        day1 = torch.FloatTensor(self.target[target_start])      # (N,)
        day5 = torch.FloatTensor(self.target[target_start + 4])  # (N,)
        targets = torch.stack([day1, day5], dim=-1)                # (N, 2)

        return features, mask, sigma_gate, sigma_loss, hurst, targets
