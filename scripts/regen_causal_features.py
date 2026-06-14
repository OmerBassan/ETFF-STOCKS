"""
One-off: regenerate Phase-2 features with the CAUSAL wavelet into a NEW parquet,
leaving the existing (leaked) Processed_Features.parquet untouched for A/B.

Output: data/output/Processed_Features_causal.parquet

Run: python scripts/regen_causal_features.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from phase2.config import config  # shared singleton used inside phase2.main

# Redirect output to a new file so the old leaked features survive for comparison.
OLD = config.output_path
NEW = OLD.parent / "Processed_Features_causal.parquet"
config.output_path = NEW

if not config.input_path.exists():
    print(f"FAILED: raw input not found at {config.input_path}")
    sys.exit(1)

print(f"Regenerating causal features:\n  input : {config.input_path}\n  output: {NEW}")
print(f"  (preserving old leaked features at {OLD})")

from phase2.main import main  # imported after output_path is patched

ok = main()
print(("REGEN OK -> " + str(NEW)) if ok else "REGEN FAILED")
sys.exit(0 if ok else 1)
