"""
Per-epoch metrics CSV logger.

Persists ONE row per (fold, epoch) so the *evolution* of every metric — especially
the individual loss components, for train AND val — is recoverable after the run,
instead of being print-only (the trainer historically kept only `best.pt`).

Design goals:
  * Robust to Colab disconnects — re-opens + flushes on every row.
  * Resume-safe — if the file exists, adopt its header and append.
  * Stable schema — columns are fixed from the first row; array fields (e.g.
    expert_usage) are flattened to `expert_usage_0..k`.
"""

import csv
from pathlib import Path
from collections.abc import Sequence


class MetricsCSVLogger:
    """Append-only per-epoch metrics CSV (one row per fold/epoch)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames = None
        # Resume: adopt the existing header so appended rows line up.
        if self.path.exists() and self.path.stat().st_size > 0:
            try:
                with open(self.path, newline="") as f:
                    header = next(csv.reader(f), None)
                if header:
                    self._fieldnames = header
            except OSError:
                self._fieldnames = None

    @staticmethod
    def _flatten(row: dict) -> dict:
        """Expand list/tuple/array values to `<key>_<i>` scalar columns."""
        out = {}
        for k, v in row.items():
            is_seq = isinstance(v, Sequence) and not isinstance(v, (str, bytes))
            is_arrayish = hasattr(v, "__len__") and hasattr(v, "__getitem__") \
                and not isinstance(v, (str, bytes, dict))
            if is_seq or is_arrayish:
                try:
                    for i, vi in enumerate(v):
                        out[f"{k}_{i}"] = float(vi)
                    continue
                except (TypeError, ValueError):
                    pass
            out[k] = v
        return out

    def log(self, row: dict):
        """Append one flattened row; write the header on first use."""
        row = self._flatten(row)
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
            with open(self.path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=self._fieldnames)
                w.writeheader()
                w.writerow({k: row.get(k, "") for k in self._fieldnames})
        else:
            with open(self.path, "a", newline="") as f:
                # extrasaction="ignore" → schema stays fixed even if a later row
                # carries an unexpected key (e.g. a differing expert count).
                w = csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore")
                w.writerow({k: row.get(k, "") for k in self._fieldnames})
