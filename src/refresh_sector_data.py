"""
Sector Data Refresh: Phase 1 (incremental fetch) + Phase 2 (causal features)
==============================================================================
Brings sector parquets up to today's date so the 2026 live backtest can run.

Phase 1 is incremental: it detects the latest date already in the raw parquet
and fetches only new trading days (e.g. 2026-02-13 -> today).
Phase 2 rebuilds the processed features parquet from scratch using the causal
factor model (no look-ahead in residual targets).

Usage
-----
    # All four sectors:
    python -m src.refresh_sector_data

    # Specific subset:
    python -m src.refresh_sector_data --sectors semiconductors grid

    # Skip Phase 2 (raw data only):
    python -m src.refresh_sector_data --phase1-only

    # Skip Phase 1 (re-compute features from existing raw data):
    python -m src.refresh_sector_data --phase2-only
"""

import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------------------

ALL_SECTORS = ["semiconductors", "grid", "regional_banks", "defense"]
PROJECT_ROOT = Path(__file__).parent.parent


def _run(cmd: list[str], step: str) -> bool:
    """Run a subprocess command, stream output, return success flag."""
    print(f"\n  >> {step}")
    print(f"     {' '.join(cmd)}\n")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"\n  [FAIL] {step} exited with code {result.returncode}")
        return False
    print(f"\n  [OK]  {step}")
    return True


def refresh_sector(sector: str, phase1: bool, phase2: bool) -> bool:
    print(f"\n{'='*60}")
    print(f"  SECTOR: {sector.upper()}")
    print(f"{'='*60}")

    if phase1:
        ok = _run(
            [sys.executable, "-m", "src.phase1.main", "--sector", sector],
            f"Phase 1 incremental fetch [{sector}]",
        )
        if not ok:
            return False

    if phase2:
        ok = _run(
            [sys.executable, "-m", "src.phase2.main",
             "--sector", sector, "--causal"],
            f"Phase 2 causal features [{sector}]",
        )
        if not ok:
            return False

    return True


def main():
    ap = argparse.ArgumentParser(
        description="Refresh sector parquets to today, then rebuild causal features.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument(
        "--sectors", nargs="+", metavar="SECTOR", default=["all"],
        help=f"Sectors to refresh. 'all' = {ALL_SECTORS}",
    )
    ap.add_argument(
        "--phase1-only", action="store_true",
        help="Only run Phase 1 (raw data fetch); skip Phase 2 feature rebuild.",
    )
    ap.add_argument(
        "--phase2-only", action="store_true",
        help="Only run Phase 2 (feature rebuild); skip Phase 1 data fetch.",
    )
    args = ap.parse_args()

    if args.phase1_only and args.phase2_only:
        print("[ERROR] --phase1-only and --phase2-only are mutually exclusive.")
        sys.exit(1)

    run_phase1 = not args.phase2_only
    run_phase2 = not args.phase1_only

    sectors = ALL_SECTORS if "all" in args.sectors else [
        s for s in args.sectors if s in ALL_SECTORS
    ]
    unknown = [s for s in args.sectors if s not in ALL_SECTORS and s != "all"]
    if unknown:
        print(f"[WARN] Unknown sectors ignored: {unknown}")
    if not sectors:
        print(f"[ERROR] No valid sectors. Choose from: {ALL_SECTORS}")
        sys.exit(1)

    today = date.today().isoformat()
    print(f"\nSector data refresh — target date: {today}")
    print(f"Sectors : {sectors}")
    print(f"Phase 1 : {'yes (incremental fetch)' if run_phase1 else 'skipped'}")
    print(f"Phase 2 : {'yes (causal features)' if run_phase2 else 'skipped'}")

    failed = []
    for sector in sectors:
        ok = refresh_sector(sector, run_phase1, run_phase2)
        if not ok:
            failed.append(sector)
            print(f"\n  [WARN] {sector} failed — continuing with remaining sectors.")

    print(f"\n{'='*60}")
    if failed:
        print(f"DONE — {len(sectors)-len(failed)}/{len(sectors)} sectors succeeded.")
        print(f"Failed: {failed}")
        print("Fix the errors above and re-run with --sectors " + " ".join(failed))
        sys.exit(1)
    else:
        print(f"DONE — all {len(sectors)} sectors updated to {today}.")
        print("\nNext: run the 2026 backtest:")
        print("  python -m src.phase6.main_backtest_2026 --sectors all --infer")


if __name__ == "__main__":
    main()
