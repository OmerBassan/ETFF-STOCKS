import argparse
import pandas as pd
from pathlib import Path

ap = argparse.ArgumentParser(description="Verify a Phase 1 output Parquet")
ap.add_argument("--sector", required=True, help="Sector stem (e.g. 'semiconductors')")
args = ap.parse_args()

path = Path("data/output") / f"Raw_Market_Data_{args.sector}.parquet"
df = pd.read_parquet(path)

print("Total shape:", df.shape)
print("\nDate range:")
dates = df.index.get_level_values("Date")
print(f"  From: {dates.min()}")
print(f"  To:   {dates.max()}")
print(f"\nUnique dates:   {dates.unique().shape[0]}")
print(f"Unique tickers: {df.index.get_level_values('Ticker').unique().shape[0]}")
print("\nLast 5 dates:")
print(sorted(dates.unique())[-5:])
