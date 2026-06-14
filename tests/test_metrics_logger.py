"""
Tests for the per-epoch metrics CSV logger (the loss-component evolution log).
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from colab_utils.metrics_logger import MetricsCSVLogger  # noqa: E402


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_writes_header_and_rows(tmp_path):
    p = tmp_path / "results" / "run_a" / "metrics.csv"
    log = MetricsCSVLogger(p)
    log.log({"fold": 0, "epoch": 1, "train_l_dist": 1.0, "val_l_dist": 1.2})
    log.log({"fold": 0, "epoch": 2, "train_l_dist": 0.8, "val_l_dist": 1.1})

    rows = _read(p)
    assert len(rows) == 2
    assert rows[0]["epoch"] == "1" and rows[1]["epoch"] == "2"
    # Train component should fall, showing the evolution we want to track.
    assert float(rows[0]["train_l_dist"]) > float(rows[1]["train_l_dist"])


def test_array_field_is_flattened(tmp_path):
    p = tmp_path / "metrics.csv"
    log = MetricsCSVLogger(p)
    log.log({"epoch": 1, "expert_usage": [0.4, 0.3, 0.2, 0.1]})
    rows = _read(p)
    assert {"expert_usage_0", "expert_usage_1", "expert_usage_2", "expert_usage_3"} \
        <= set(rows[0].keys())
    assert float(rows[0]["expert_usage_3"]) == 0.1


def test_resume_appends_without_new_header(tmp_path):
    p = tmp_path / "metrics.csv"
    MetricsCSVLogger(p).log({"epoch": 1, "val_loss": 3.0})
    # New process / new logger over the same file (simulates a Colab reconnect).
    MetricsCSVLogger(p).log({"epoch": 2, "val_loss": 2.5})

    with open(p, newline="") as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    assert lines[0].startswith("epoch")          # exactly one header
    assert sum(1 for ln in lines if ln.startswith("epoch,")) == 1
    assert len(_read(p)) == 2


def test_stable_schema_ignores_unexpected_keys(tmp_path):
    p = tmp_path / "metrics.csv"
    log = MetricsCSVLogger(p)
    log.log({"epoch": 1, "val_loss": 3.0})
    # A later row carrying an extra column must not corrupt the fixed schema.
    log.log({"epoch": 2, "val_loss": 2.0, "surprise": 9})
    rows = _read(p)
    assert "surprise" not in rows[0]
    assert len(rows) == 2 and rows[1]["val_loss"] == "2.0"


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        test_writes_header_and_rows(base / "a")
        test_array_field_is_flattened(base / "b")
        test_resume_appends_without_new_header(base / "c")
        test_stable_schema_ignores_unexpected_keys(base / "d")
    print("metrics logger: all standalone checks PASS")
