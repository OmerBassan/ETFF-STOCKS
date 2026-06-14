import numpy as np
import pandas as pd
from hmmlearn import hmm
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

class HMMRegimeDetector:
    """
    HMMRegimeDetector
    =================
    Fits one 3-state GaussianHMM per ETF via Baum-Welch.
    Normalizes states so that:
      State 0: Bull (Highest mean return)
      State 1: Bear (Medium mean return)
      State 2: Crisis (Lowest mean return)

    This provides a stable 'regime compass' for the MoE Gate.
    """

    def __init__(self, n_states: int = 3, n_iter: int = 100, tol: float = 1e-4):
        self.n_states = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.models: Dict[str, hmm.GaussianHMM] = {}
        self.state_map: Dict[str, np.ndarray] = {}  # Map from HMM internal states to [Bull, Bear, Crisis]

    def fit(self, returns_df: pd.DataFrame):
        """
        Fits one HMM per column in the returns_df.
        """
        for ticker in returns_df.columns:
            data = returns_df[ticker].dropna().values.reshape(-1, 1)
            if len(data) < 100:
                continue

            model = hmm.GaussianHMM(
                n_components=self.n_states,
                covariance_type="diag",  # more stable for 1D
                n_iter=self.n_iter,
                tol=self.tol,
                random_state=42,
                min_covar=1e-6  # prevent singular matrices
            )
            model.fit(data)

            # Sort states by mean return: highest mean = Bull (0), lowest = Crisis (2)
            # hmmlearn means are in model.means_ shape (n_components, 1)
            means = model.means_.flatten()
            
            # argsort descending: highest mean first
            sorted_indices = np.argsort(-means) 
            
            # mapping: mapping[internal_state] = sorted_rank
            # if internal state 'i' is the one with highest mean, mapping[i] = 0
            mapping = np.zeros(self.n_states, dtype=int)
            for rank, internal_idx in enumerate(sorted_indices):
                mapping[internal_idx] = rank
            
            self.models[ticker] = model
            self.state_map[ticker] = mapping

    def get_posteriors(self, ticker: str, window_returns: np.ndarray) -> np.ndarray:
        """
        Get posteriors for the last timestep of the window.
        
        Args:
            ticker: Asset ticker
            window_returns: (T, 1) array of recent returns
            
        Returns:
            gamma: (3,) array [P(Bull), P(Bear), P(Crisis)]
        """
        if ticker not in self.models:
            # Fallback if ticker was not in training
            return np.array([1/self.n_states] * self.n_states)

        model = self.models[ticker]
        mapping = self.state_map[ticker]

        try:
            # predict_proba returns (T, n_components)
            posteriors = model.predict_proba(window_returns.reshape(-1, 1))
            last_gamma_internal = posteriors[-1]  # (n_components,)
            
            # Remap to [Bull, Bear, Crisis]
            gamma = np.zeros(self.n_states)
            for internal_idx, rank in enumerate(mapping):
                gamma[rank] = last_gamma_internal[internal_idx]
            
            return gamma
        except:
            return np.array([1/self.n_states] * self.n_states)

    def save(self, file_path: str):
        with open(file_path, 'wb') as f:
            pickle.dump({'models': self.models, 'state_map': self.state_map}, f)

    def load(self, file_path: str):
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
            self.models = data['models']
            self.state_map = data['state_map']

if __name__ == "__main__":
    # Quick test code
    print("Testing HMMRegimeDetector...")
    dates = pd.date_range('2020-01-01', periods=500)
    # Simulate Bull (mean 0.001, std 0.01) and Bear (mean -0.002, std 0.02)
    s1 = np.random.normal(0.001, 0.005, 250)
    s2 = np.random.normal(-0.002, 0.015, 250)
    rets = np.concatenate([s1, s2])
    # Add a tiny bit of noise to avoid any precision issues
    rets += np.random.normal(0, 1e-6, len(rets))
    df = pd.DataFrame({'ETF1': rets}, index=dates)
    
    detector = HMMRegimeDetector()
    detector.fit(df)
    
    # Check posteriors for recent bull-like and bear-like data
    gamma_bull = detector.get_posteriors('ETF1', np.random.normal(0.001, 0.008, 60))
    gamma_bear = detector.get_posteriors('ETF1', np.random.normal(-0.005, 0.02, 60))
    
    print(f"Posteriors (Bull data): {gamma_bull}")
    print(f"Posteriors (Bear data): {gamma_bear}")
    print("State 0 (Bull) should be higher in first, lower in second.")
